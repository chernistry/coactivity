//! Projection of canonical events. The caller parses zones and retains the
//! complete source record, attributes, access policy, and provenance.
use crate::Error;
use std::collections::{btree_map::Entry, BTreeMap};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TimeKind {
    Event,
    Inferred,
    Batch,
    Unknown,
}

/// Object and parent lists are sorted and unique in canonical records.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Event<'a> {
    pub namespace: &'a str,
    pub source_system: &'a str,
    pub event_id: &'a str,
    pub actor_id: &'a str,
    pub event_us: Option<i64>,
    pub observed_us: i64,
    pub imported_us: Option<i64>,
    pub kind: TimeKind,
    pub objects: &'a [&'a str],
    pub parent_event_ids: &'a [&'a str],
}

fn valid(label: &str) -> bool {
    !label.is_empty() && label.chars().count() <= 4096 && label.chars().all(|c| c >= ' ')
}

impl Event<'_> {
    pub fn usable_time(&self) -> Option<i64> {
        match self.kind {
            TimeKind::Event | TimeKind::Inferred => self.event_us,
            TimeKind::Batch | TimeKind::Unknown => None,
        }
    }

    pub fn validate(&self) -> Result<(), Error> {
        if ![
            self.namespace,
            self.source_system,
            self.event_id,
            self.actor_id,
        ]
        .into_iter()
        .all(valid)
        {
            return Err(Error::Invalid("invalid event identifier"));
        }
        if self.kind == TimeKind::Event && self.event_us.is_none() {
            return Err(Error::Invalid("missing event timestamp"));
        }
        for ids in [self.objects, self.parent_event_ids] {
            if !ids.iter().all(|id| valid(id)) || !ids.windows(2).all(|p| p[0] < p[1]) {
                return Err(Error::Invalid("noncanonical event references"));
            }
        }
        if self.parent_event_ids.contains(&self.event_id) {
            return Err(Error::Invalid("self parent event"));
        }
        Ok(())
    }
}

/// One row per namespace-scoped event identifier, with all corresponding input
/// positions for lineage. Conflicting projections fail closed. Callers must
/// also check any full-record fields omitted from this projection.
#[derive(Debug, Eq, PartialEq)]
pub struct IndexedEvent {
    pub rows: Vec<usize>,
}

pub fn event_index(events: &[Event<'_>]) -> Result<Vec<IndexedEvent>, Error> {
    let mut index = BTreeMap::new();
    for (row, event) in events.iter().enumerate() {
        event.validate()?;
        let key = (event.namespace, event.event_id);
        match index.entry(key) {
            Entry::Vacant(slot) => {
                slot.insert(IndexedEvent { rows: vec![row] });
            }
            Entry::Occupied(mut slot) => {
                let representative = &events[slot.get().rows[0]];
                // Observation/import times describe an individual receipt.
                let same_clocks = Event {
                    observed_us: representative.observed_us,
                    imported_us: representative.imported_us,
                    ..event.clone()
                };
                if representative != &same_clocks {
                    return Err(Error::Invalid("conflicting event identifier"));
                }
                slot.get_mut().rows.push(row);
            }
        }
    }
    Ok(index.into_values().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Event<'static> {
        Event {
            namespace: "service",
            source_system: "queue",
            event_id: "e1",
            actor_id: "worker",
            event_us: Some(12),
            observed_us: 14,
            imported_us: Some(26),
            kind: TimeKind::Event,
            objects: &["job"],
            parent_event_ids: &[],
        }
    }

    #[test]
    fn stable_index_retains_duplicates_and_rejects_conflicts() {
        let a = sample();
        let mut b = sample();
        b.event_id = "e0";
        let mut copy = sample();
        copy.observed_us += 1;
        copy.imported_us = None;
        let labels = event_index(&[a.clone(), b, copy]).unwrap();
        assert_eq!(labels[0].rows, [1]);
        assert_eq!(labels[1].rows, [0, 2]);
        let mut conflict = sample();
        conflict.actor_id = "other";
        assert!(event_index(&[a, conflict]).is_err());
    }

    #[test]
    fn observation_and_import_never_supply_event_time() {
        let mut event = sample();
        assert_eq!(event.usable_time(), Some(12));
        event.kind = TimeKind::Batch;
        assert_eq!(event.usable_time(), None);
        event.kind = TimeKind::Unknown;
        event.event_us = None;
        assert!(event.validate().is_ok());
        assert_eq!(event.usable_time(), None);
        event.kind = TimeKind::Event;
        assert!(event.validate().is_err());
        event.kind = TimeKind::Inferred;
        event.parent_event_ids = &["e1"];
        assert!(event.validate().is_err());
    }
}
