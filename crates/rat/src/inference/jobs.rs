use std::{
    collections::BTreeMap,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Condvar, Mutex},
    thread::{Builder, JoinHandle},
    time::{Duration, Instant},
};

use crate::{Fault, Result};

const COMPUTATIONS: usize = 2;

pub(super) struct Jobs<T> {
    active: Mutex<BTreeMap<String, Entry<T>>>,
}

impl<T> Default for Jobs<T> {
    fn default() -> Self {
        Self {
            active: Mutex::new(BTreeMap::new()),
        }
    }
}

struct Entry<T> {
    job: Arc<Job<T>>,
    thread: Option<JoinHandle<()>>,
    used: Instant,
}

pub(super) struct Job<T> {
    result: Mutex<Option<std::result::Result<Arc<T>, String>>>,
    ready: Condvar,
}

impl<T: Send + Sync + 'static> Jobs<T> {
    pub(super) fn start(
        &self,
        key: String,
        compute: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<Arc<Job<T>>> {
        let mut active = self.active.lock().map_err(|_| poisoned())?;
        for entry in active.values_mut() {
            if entry.thread.as_ref().is_some_and(JoinHandle::is_finished)
                && let Some(thread) = entry.thread.take()
            {
                let _ = thread.join();
            }
        }
        active.retain(|_, entry| entry.thread.is_some() || !entry.job.failed());
        if let Some(entry) = active.get_mut(&key) {
            entry.used = Instant::now();
            return Ok(Arc::clone(&entry.job));
        }
        if active
            .values()
            .filter(|entry| entry.thread.is_some())
            .count()
            >= COMPUTATIONS
        {
            return Err(Fault::InferenceBusy);
        }
        // Keep the last completed result in memory even if it did not fit on disk.
        let latest = active
            .iter()
            .filter(|(_, entry)| entry.thread.is_none())
            .max_by_key(|(_, entry)| entry.used)
            .map(|(key, _)| key.clone());
        active.retain(|key, entry| entry.thread.is_some() || latest.as_ref() == Some(key));

        let job = Arc::new(Job {
            result: Mutex::new(None),
            ready: Condvar::new(),
        });
        let sender = Arc::clone(&job);
        let thread = Builder::new()
            .name("rat-ensemble".into())
            .spawn(move || {
                let result = match catch_unwind(AssertUnwindSafe(compute)) {
                    Ok(Ok(value)) => Ok(Arc::new(value)),
                    Ok(Err(fault)) => Err(fault.to_string()),
                    Err(_) => Err("Ensemble worker panicked".into()),
                };
                if let Ok(mut place) = sender.result.lock() {
                    *place = Some(result);
                    sender.ready.notify_all();
                }
            })
            .map_err(anyhow::Error::from)?;
        active.insert(
            key,
            Entry {
                job: Arc::clone(&job),
                thread: Some(thread),
                used: Instant::now(),
            },
        );
        Ok(job)
    }
}

impl<T> Drop for Jobs<T> {
    fn drop(&mut self) {
        let active = self
            .active
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for entry in active.values_mut() {
            if let Some(thread) = entry.thread.take() {
                let _ = thread.join();
            }
        }
    }
}

impl<T> Job<T> {
    fn failed(&self) -> bool {
        self.result
            .lock()
            .is_ok_and(|result| result.as_ref().is_some_and(std::result::Result::is_err))
    }

    pub(super) fn wait(&self, timeout: Option<Duration>) -> Result<Option<Arc<T>>> {
        let result = self.result.lock().map_err(|_| poisoned())?;
        let result = match timeout {
            Some(timeout) => self
                .ready
                .wait_timeout_while(result, timeout, |result| result.is_none())
                .map(|(result, _)| result)
                .map_err(|_| poisoned())?,
            None => self
                .ready
                .wait_while(result, |result| result.is_none())
                .map_err(|_| poisoned())?,
        };
        match result.as_ref() {
            Some(Ok(value)) => Ok(Some(Arc::clone(value))),
            Some(Err(detail)) => Err(Fault::Inference(detail.clone())),
            None => Ok(None),
        }
    }
}

fn poisoned() -> Fault {
    Fault::Inference("Ensemble worker lock poisoned".into())
}
