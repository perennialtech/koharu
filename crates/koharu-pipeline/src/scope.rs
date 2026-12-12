use std::{
    collections::{BTreeSet, VecDeque},
    sync::Arc,
};

use anyhow::{Result, bail};
use koharu_scene::{
    EntityId, FitsTo, FlowsIn, Geometry, Inside, Presents, RecognizedFrom, RelationSpec, Snapshot,
};
use serde::{Deserialize, Serialize};

use crate::Stage;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct Bounds {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Bounds {
    fn validate(self) -> Result<()> {
        if self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.width > 0.0
            && self.height > 0.0
        {
            Ok(())
        } else {
            bail!("region bounds must be finite and non-empty")
        }
    }

    pub(crate) fn intersects(self, geometry: &Geometry) -> bool {
        let Some((min_x, min_y, max_x, max_y)) = geometry_extents(geometry) else {
            return false;
        };
        min_x < self.x + self.width
            && max_x > self.x
            && min_y < self.y + self.height
            && max_y > self.y
    }
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(tag = "scope", content = "value", rename_all = "snake_case")]
pub enum Scope {
    #[default]
    Project,
    Pages(Vec<EntityId>),
    Region {
        page: EntityId,
        bounds: Bounds,
    },
    Entities(Vec<EntityId>),
}

#[derive(Clone, Debug)]
pub(crate) struct NormalizedScope {
    pub pages: Vec<EntityId>,
    pub entities: Option<Arc<BTreeSet<EntityId>>>,
    pub region: Option<Bounds>,
}

impl NormalizedScope {
    pub(crate) fn new(snapshot: &Snapshot, scope: &Scope, stages: &[Stage]) -> Result<Self> {
        let mut entities = None;
        let selected = match scope {
            Scope::Project => None,
            Scope::Pages(ids) => {
                if ids.is_empty() {
                    bail!("page scope is empty");
                }
                let pages = ids.iter().copied().collect::<BTreeSet<_>>();
                for &id in &pages {
                    snapshot.page(id)?;
                }
                Some(pages)
            }
            Scope::Region { page, bounds } => {
                snapshot.page(*page)?;
                bounds.validate()?;
                return Ok(Self {
                    pages: vec![*page],
                    entities: None,
                    region: Some(*bounds),
                });
            }
            Scope::Entities(ids) => {
                if stages
                    .iter()
                    .any(|stage| matches!(stage, Stage::Detection | Stage::Inpainting))
                {
                    bail!("detection and inpainting do not support entity-only scope");
                }
                if ids.is_empty() {
                    bail!("entity scope is empty");
                }
                let mut pages = BTreeSet::new();
                let mut hierarchy = BTreeSet::new();
                for id in ids.iter().copied().collect::<BTreeSet<_>>() {
                    pages.insert(snapshot.page_for(id)?);
                    hierarchy.extend(snapshot.subtree(id)?.map(|entity| entity.id()));
                }
                entities = Some(Arc::new(semantic_closure(snapshot, hierarchy)));
                Some(pages)
            }
        };
        let pages = snapshot
            .pages()
            .map(|page| page.id())
            .filter(|id| selected.as_ref().is_none_or(|pages| pages.contains(id)))
            .collect();
        Ok(Self {
            pages,
            entities,
            region: None,
        })
    }
}

fn semantic_closure(snapshot: &Snapshot, mut entities: BTreeSet<EntityId>) -> BTreeSet<EntityId> {
    let mut pending = entities.iter().copied().collect::<VecDeque<_>>();
    while let Some(entity) = pending.pop_front() {
        for relation in snapshot
            .relations_from(entity, None)
            .chain(snapshot.relations_to(entity, None))
        {
            let value = relation.value();
            if ![
                Presents::KIND,
                RecognizedFrom::KIND,
                FitsTo::KIND,
                FlowsIn::KIND,
                Inside::KIND,
            ]
            .contains(&value.kind.as_str())
            {
                continue;
            }
            for related in [value.source, value.target] {
                if entities.insert(related) {
                    pending.push_back(related);
                }
            }
        }
    }
    entities
}

pub(crate) fn contains_entity(
    snapshot: &Snapshot,
    page: EntityId,
    entities: Option<&BTreeSet<EntityId>>,
    region: Option<Bounds>,
    entity: EntityId,
) -> Result<bool> {
    if snapshot.page_for(entity)? != page {
        return Ok(false);
    }
    if let Some(entities) = entities {
        return Ok(entities.contains(&entity));
    }
    let Some(bounds) = region else {
        return Ok(true);
    };
    Ok(snapshot
        .component::<Geometry>(entity)?
        .is_some_and(|geometry| bounds.intersects(&geometry)))
}

pub(crate) fn geometry_extents(geometry: &Geometry) -> Option<(f64, f64, f64, f64)> {
    let first = geometry.points.first()?;
    let mut min_x = first.x;
    let mut min_y = first.y;
    let mut max_x = first.x;
    let mut max_y = first.y;
    for point in &geometry.points[1..] {
        min_x = min_x.min(point.x);
        min_y = min_y.min(point.y);
        max_x = max_x.max(point.x);
        max_y = max_y.max(point.y);
    }
    Some((min_x, min_y, max_x, max_y))
}
