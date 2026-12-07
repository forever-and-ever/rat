use rat_engine::check::{Graph, Node, Plate, Target, Type};

use crate::{Fault, Result};

pub(super) const MAX_QUANTITIES: usize = 128;

pub(super) fn queries(graph: &Graph) -> Result<Vec<String>> {
    let mut queries = Vec::new();
    for target in &graph.targets {
        let node = graph.nodes.get(target.node.0).ok_or_else(invalid_target)?;
        let plates = node
            .plates
            .iter()
            .map(|id| graph.plates.get(id.0).ok_or_else(invalid_target))
            .collect::<Result<Vec<_>>>()?;
        for reference in references(target, node, &plates)? {
            match &node.value_type {
                Type::Real | Type::Count => queries.push(reference),
                Type::Bool => queries.push(format!("P({reference})")),
                Type::Level(levels) => {
                    for id in levels {
                        let level = graph.levels.get(id.0).ok_or_else(invalid_target)?;
                        queries.push(format!("P({reference} == {level})"));
                        if queries.len() > MAX_QUANTITIES {
                            return Err(too_many());
                        }
                    }
                }
                Type::Correlation(_) => return Err(invalid_target()),
            }
            if queries.len() > MAX_QUANTITIES {
                return Err(too_many());
            }
        }
    }
    if queries.is_empty() {
        return Err(Fault::Input("the Targets contain no elements".into()));
    }
    Ok(queries)
}

fn references(target: &Target, node: &Node, plates: &[&Plate]) -> Result<Vec<String>> {
    if plates.is_empty() {
        return Ok(vec![node.name.clone()]);
    }
    let reference = |indices: &[usize]| {
        let coordinates = plates
            .iter()
            .zip(indices)
            .map(|(plate, &index)| {
                plate
                    .index(index)
                    .map(|at| at.to_string())
                    .ok_or_else(invalid_target)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(format!("{}[{}]", node.name, coordinates.join(", ")))
    };
    if let Some(indices) = &target.element {
        return reference(indices).map(|value| vec![value]);
    }
    let elements = plates
        .iter()
        .try_fold(1_usize, |n, plate| n.checked_mul(plate.extent))
        .filter(|&n| n <= MAX_QUANTITIES)
        .ok_or_else(too_many)?;
    let mut output = Vec::with_capacity(elements);
    let mut indices = vec![0; plates.len()];
    for mut position in 0..elements {
        for (plate, index) in plates.iter().zip(&mut indices).rev() {
            *index = position % plate.extent;
            position /= plate.extent;
        }
        output.push(reference(&indices)?);
    }
    Ok(output)
}

pub(super) fn too_many() -> Fault {
    Fault::Input(format!(
        "at most {MAX_QUANTITIES} quantities per readout; send explicit queries for a subset"
    ))
}

fn invalid_target() -> Fault {
    Fault::Inference("invalid Target in a checked graph".into())
}
