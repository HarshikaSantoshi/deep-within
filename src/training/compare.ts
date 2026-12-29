import type { ExperimentSession, Plan, Trial } from '../state/experimentSession';
import type { TrainingConfig } from '../types';
import { Trainer, initial, estimate } from './trainer';

export async function compare({store}:ExperimentSession, plans:[Plan,Plan], shared:TrainingConfig) {
  const {dataset,trainer}=store.getState();
  if(!dataset||trainer)return;
  const trials=plans.map(({model,settings})=>{
    const architecture={...structuredClone(model),seed:shared.seed};
    const config={...settings,seed:shared.seed,dataset:dataset.manifest.id,trainSubsetFraction:shared.trainSubsetFraction};
    const check=estimate(config,architecture,dataset.manifest);
    if(!check.ok)throw Error(check.issues.map(i=>i.message).join(' '));
    return {model:architecture,settings:config,progress:initial()};
  }) as [Trial,Trial];
  for(const [selected,trial] of trials.entries()){
    const run=new Trainer(trial.settings,progress=>{
      trial.progress=progress;
      if(selected===1 && !trial.matched && progress.step===1 && trial.run?.history.length){
        const a=trials[0].run?.history.find(f=>f.step===1);
        if(a)trial.matched=trial.run.history[0]!.changes.filter(c=>{
          const other=a.changes.find(v=>v.name===c.name&&v.layerId===c.layerId);
          return other && c.shape.join()===other.shape.join() && c.before.every((v,i)=>v===other.before[i]);
        }).map(c=>c.layerId+'/'+c.name);
      }
      store.setState({progress});
    },trial.model,dataset.manifest);
    trial.run=run;
    store.setState({trials,selected,originalConfig:shared,trainer:run,config:trial.settings,progress:trial.progress});
    await run.run(dataset);
    if(store.getState().trainer!==run || trial.progress.status!=='completed')break;
  }
}
