use koharu_scene::EntityId;

use crate::Stage;

// Every page has the same dependencies. With one job per stage, no stage
// can overtake its own earlier pages, so a cursor describes its whole queue.
struct Cursor {
    stage: Stage,
    next: usize,
    running: bool,
}

pub(crate) struct Scheduler<'a> {
    pages: &'a [EntityId],
    stages: Vec<Cursor>,
}

impl<'a> Scheduler<'a> {
    pub(crate) fn new(pages: &'a [EntityId], stages: &[Stage]) -> Self {
        Self {
            pages,
            stages: stages
                .iter()
                .map(|&stage| Cursor {
                    stage,
                    next: 0,
                    running: false,
                })
                .collect(),
        }
    }

    pub(crate) fn start_next(&mut self) -> Option<(EntityId, Stage)> {
        // Bound the number of pages retaining decoded images.
        let oldest = self.stages.iter().map(|cursor| cursor.next).min()?;
        let end = self.pages.len().min(oldest + self.stages.len());
        let (index, _) = self
            .stages
            .iter()
            .enumerate()
            .filter(|(_, cursor)| {
                !cursor.running
                    && cursor.next < end
                    && cursor.stage.prerequisite().is_none_or(|required| {
                        self.stages
                            .iter()
                            .all(|other| other.stage != required || other.next > cursor.next)
                    })
            })
            .min_by_key(|(_, cursor)| cursor.next)?;
        let cursor = &mut self.stages[index];
        cursor.running = true;
        Some((self.pages[cursor.next], cursor.stage))
    }

    /// Returns true when the page can release its decoded images.
    pub(crate) fn complete_stage(&mut self, page: EntityId, stage: Stage) -> bool {
        let cursor = self
            .stages
            .iter_mut()
            .find(|cursor| cursor.stage == stage)
            .expect("scheduled stage");
        let index = cursor.next;
        debug_assert!(cursor.running && self.pages[index] == page);
        cursor.running = false;
        cursor.next += 1;
        self.stages.iter().all(|cursor| cursor.next > index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pages(count: usize) -> Vec<EntityId> {
        (0..count).map(|_| EntityId::new()).collect()
    }

    #[test]
    fn starts_pages_in_order_and_models_independently() {
        let pages = pages(2);
        let mut scheduler = Scheduler::new(&pages, &Stage::ALL);

        let first = scheduler.start_next().unwrap();
        assert_eq!(first, (pages[0], Stage::Detection));
        assert!(scheduler.start_next().is_none());

        assert!(!scheduler.complete_stage(pages[0], Stage::Detection));
        let ocr = scheduler.start_next().unwrap();
        let inpainting = scheduler.start_next().unwrap();
        let next_page = scheduler.start_next().unwrap();
        assert_eq!(ocr, (pages[0], Stage::Ocr));
        assert_eq!(inpainting, (pages[0], Stage::Inpainting));
        assert_eq!(next_page, (pages[1], Stage::Detection));

        assert!(!scheduler.complete_stage(pages[0], Stage::Ocr));
        let translation = scheduler.start_next().unwrap();
        assert_eq!(translation, (pages[0], Stage::Translation));
        assert!(scheduler.start_next().is_none());
        assert!(!scheduler.complete_stage(pages[1], Stage::Detection));
        assert_eq!(scheduler.start_next(), Some((pages[1], Stage::Ocr)));
        assert!(scheduler.start_next().is_none());
    }

    #[test]
    fn sliding_window_backpressures_fast_upstream_models() {
        let pages = pages(4);
        let stages = [Stage::Detection, Stage::Ocr, Stage::Inpainting];
        let mut scheduler = Scheduler::new(&pages, &stages);

        assert_eq!(scheduler.start_next(), Some((pages[0], Stage::Detection)));
        assert!(!scheduler.complete_stage(pages[0], Stage::Detection));
        assert_eq!(scheduler.start_next(), Some((pages[0], Stage::Ocr)));
        assert_eq!(scheduler.start_next(), Some((pages[0], Stage::Inpainting)));

        for page in &pages[1..3] {
            assert_eq!(scheduler.start_next(), Some((*page, Stage::Detection)));
            assert!(!scheduler.complete_stage(*page, Stage::Detection));
        }
        assert!(scheduler.start_next().is_none());

        assert!(!scheduler.complete_stage(pages[0], Stage::Ocr));
        assert!(scheduler.complete_stage(pages[0], Stage::Inpainting));
        assert_eq!(scheduler.start_next(), Some((pages[1], Stage::Ocr)));
    }
}
