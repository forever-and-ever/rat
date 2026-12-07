//! Standalone stdio MCP worker. Managed deployment supplies its own stable host.

mod args;
mod model;
mod porcelain;
mod tools;

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use eternalist_apps::ApplicationPaths;
use libmcp::{
    Generation, LifecycleState, OperationalLedger, RolloutState, RpcMethod, WorkerHandshakePhase,
};
use rat_contract::PRODUCT_NAME;
use rmcp::{
    ErrorData, RoleServer, ServerHandler, ServiceExt as _,
    model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ErrorCode,
        Implementation, ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig,
    },
    service::{NotificationContext, RequestContext},
};
use serde_json::{Value, json};
use tokio::sync::Semaphore;

use crate::{
    Fault, Result, application_paths,
    data::Data,
    inference::{Engine, Inference},
    mailbox::{Mailbox, SessionId},
    state::State,
};

use args::{Command, Render};
use porcelain::Projection;

/// The MCP server name; `.mcp-depot.toml` repeats it as `name`.
const SERVER: &str = "rat";

pub(super) fn serve() -> Result<()> {
    let paths = application_paths()?;
    let worker = Worker {
        data: Data::new(&paths.data),
        mailbox: Mailbox::new(&paths),
        state: State::new(&paths.state),
        session: SessionId::new()?,
        inference: Engine::default(),
        paths,
        started: Instant::now(),
        initialized: AtomicBool::new(false),
        ledger: Mutex::new(OperationalLedger::new(Generation::genesis())),
        slots: Arc::new(Semaphore::new(4)),
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(anyhow::Error::from)?;
    runtime.block_on(async {
        let service = Server(Arc::new(worker))
            .serve(rmcp::transport::stdio())
            .await
            .map_err(anyhow::Error::from)?;
        service.waiting().await.map_err(anyhow::Error::from)?;
        Ok(())
    })
}

struct Worker<I> {
    paths: ApplicationPaths,
    data: Data,
    state: State,
    mailbox: Mailbox,
    session: SessionId,
    inference: I,
    started: Instant,
    initialized: AtomicBool,
    ledger: Mutex<OperationalLedger>,
    slots: Arc<Semaphore>,
}

struct Server<I>(Arc<Worker<I>>);

impl<I: Inference> ServerHandler for Server<I> {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new(SERVER, env!("CARGO_PKG_VERSION")).with_title(PRODUCT_NAME))
            .with_instructions("Rat builds Bayesian models and reads beliefs. No decisions, utilities or policies.")
    }

    async fn on_initialized(&self, _: NotificationContext<RoleServer>) {
        self.0.initialized.store(true, Ordering::Release);
    }

    fn list_tools(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> impl Future<Output = std::result::Result<ListToolsResult, ErrorData>> + Send + '_ {
        std::future::ready(Ok(ListToolsResult::with_all_items(
            Command::ALL.iter().map(|tool| tool.declaration()).collect(),
        )))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _: RequestContext<RoleServer>,
    ) -> std::result::Result<CallToolResponse, ErrorData> {
        let tool = Command::named(&request.name)
            .ok_or_else(|| ErrorData::new(ErrorCode::METHOD_NOT_FOUND, "unknown Rat tool", None))?;
        let Ok(permit) = self.0.slots.clone().try_acquire_owned() else {
            let render = request
                .arguments
                .as_ref()
                .and_then(|args| args.get("render"))
                .cloned()
                .map(Render::parse)
                .transpose();
            let reply = match render {
                Ok(render) => result(render.unwrap_or_default(), Err(Fault::Busy)),
                Err(fault) => result(Render::Porcelain, Err(fault)),
            };
            return Ok(reply.into());
        };
        let worker = Arc::clone(&self.0);
        let reply = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            worker.invoke(tool, request.arguments.unwrap_or_default())
        })
        .await
        .map_err(|_| ErrorData::internal_error("Rat worker failed", None))?;
        Ok(reply.into())
    }
}

impl<I: Inference> Worker<I> {
    fn invoke(&self, tool: Command, mut args: serde_json::Map<String, Value>) -> CallToolResult {
        let start = Instant::now();
        let method = RpcMethod::try_new(tool.name().to_owned());
        if let Ok(method) = &method {
            self.track(|ledger| ledger.record_request(method.clone()));
        }
        let (render, response) = match args.remove("render").map(Render::parse).transpose() {
            Ok(render) => (
                render.unwrap_or_default(),
                tool.dispatch(self, Value::Object(args)),
            ),
            Err(fault) => (Render::default(), Err(fault)),
        };
        if let Ok(method) = &method {
            let elapsed = elapsed_millis(start);
            if let Err(fault) = &response {
                self.track(|ledger| ledger.record_response_error(method, elapsed, fault.code()));
            } else {
                self.track(|ledger| ledger.record_success(method, elapsed));
            }
        }
        result(render, response)
    }

    fn track(
        &self,
        record: impl FnOnce(
            &mut OperationalLedger,
        ) -> std::result::Result<(), libmcp::OperationalMetricError>,
    ) {
        if let Ok(mut ledger) = self.ledger.lock()
            && let Err(error) = record(&mut ledger)
        {
            eprintln!("rat mcp: telemetry: {error}");
        }
    }

    fn operational(&self, telemetry: bool) -> Result<Projection> {
        let ledger = self
            .ledger
            .lock()
            .map_err(|_| Fault::Platform(anyhow::anyhow!("telemetry lock poisoned")))?;
        let uptime = elapsed_millis(self.started);
        let (state, phase) = if self.initialized.load(Ordering::Acquire) {
            (LifecycleState::Ready, WorkerHandshakePhase::Ready)
        } else {
            (LifecycleState::Starting, WorkerHandshakePhase::Initializing)
        };
        if telemetry {
            Projection::new(ledger.telemetry_snapshot(uptime, state, phase))
        } else {
            Projection::new(ledger.health_snapshot(
                uptime,
                state,
                phase,
                Some(RolloutState::Stable),
            ))
        }
    }
}

fn result(render: Render, response: Result<Projection>) -> CallToolResult {
    let failed = response.is_err();
    let response = match response {
        Ok(reply) => reply,
        Err(fault) => Projection::from_object(json!({
            "code": fault.code(),
            "message": fault.public_message(),
        })),
    };
    match render {
        Render::Porcelain => {
            let content = vec![ContentBlock::text(response.porcelain())];
            if failed {
                CallToolResult::error(content)
            } else {
                CallToolResult::success(content)
            }
        }
        Render::Json => {
            let mut output = CallToolResult::success(Vec::new());
            output.structured_content = Some(response.into_object());
            output.is_error = Some(failed);
            output
        }
    }
}

fn elapsed_millis(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}
