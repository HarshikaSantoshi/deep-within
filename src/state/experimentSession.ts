import type { Prepared } from '../training/datasets';
import { createStore } from 'zustand/vanilla';
import type { Trainer, Progress } from '../training/trainer';
import type { Architecture, TrainingConfig } from '../types';

export interface Plan {
  model:Architecture;
  settings:TrainingConfig;
}
export interface Trial extends Plan {
  run?: Trainer;
  progress: Progress;
  matched?:string[];
}
type Pair<T>=[T,T];


interface Session {
  dataset?: Prepared;
  model?: 'compact' | 'architect';
  useWeights?: boolean;
  trainer?: Trainer;
  config?: TrainingConfig;
  progress?: Progress;
  plans?:Pair<Plan>;
  trials?:Pair<Trial>;
  selected?:number;
  originalConfig?:TrainingConfig;
}

// Each mode owns its run and optimizer slots.
export function createExperimentSession() {
  const store = createStore<Session>(() => ({}));
  return {
    store,
    select(index: number) {
      const {trials}=store.getState();
      const trial=trials?.[index];
      if(trial?.run && !trials!.some(t=>['running','paused','stopping'].includes(t.progress.status)))
        store.setState({trainer:trial.run,progress:trial.progress,config:trial.settings,selected:index});
    },
    reset() {
      const {config,dataset,model,useWeights,plans,trials,trainer,originalConfig}=store.getState();
      if(trials)trials.forEach(t=>t.run?.dispose());
      else trainer?.dispose();
      store.setState({config:originalConfig??config,dataset,model,useWeights,plans}, true);
    },
  };
}

export type ExperimentSession = ReturnType<typeof createExperimentSession>;

export type ExperimentMode = 'single' | 'comparison';

export function createExperimentTabs() {
  const single = createExperimentSession();
  const comparison = createExperimentSession();
  const mode = createStore<{ active: ExperimentMode; visitedBoth: boolean }>(() =>
    ({ active: 'single', visitedBoth: false }));
  const sessions = { single, comparison };
  return {
    mode,
    sessions,
    switchTo(next: ExperimentMode) {
      const current = mode.getState();
      if (current.active === next) return;
      const previous = sessions[current.active].store.getState();
      previous.trainer?.pause();
      // Share the immutable applied split on first entry. Reapplying data
      // replaces only that tab's reference and never invalidates another run.
      if (!current.visitedBoth) {
        sessions[next].store.setState({ dataset: previous.dataset, config: previous.config });
      }
      mode.setState({ active: next, visitedBoth: true });
    },
    dispose() {
      single.reset();
      comparison.reset();
    },
  };
}

export type ExperimentTabs = ReturnType<typeof createExperimentTabs>;
