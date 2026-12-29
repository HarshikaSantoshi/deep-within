import { buildWeightsFile } from '../engine/weights';
import { defaults, loadDataset, preview, type Prepared } from '../training/datasets';
import { useProjectStore } from '../state/projectStore';
import { useRuntimeStore } from '../state/runtimeStore';
import { useInputStore } from '../state/inputStore';
import { createExperimentTabs } from '../state/experimentSession';
import { useGuide } from '../state/guide';
import type { Lesson } from './lessons';

export const filters={
  'Sobel X':[-1,0,1,-2,0,2,-1,0,1],
  'Sobel Y':[-1,-2,-1,0,0,0,1,2,1],
  Gaussian:[1,2,1,2,4,2,1,2,1].map(v=>v/16),
  Sharpen:[0,-1,0,-1,5,-1,0,-1,0],
};

export function confirmDiscard(){
  return window.confirm('Discard this temporary guide, its edits and training results? Download anything you want to keep first. Your original project and its runs will be preserved.');
}

// Only invoked on the library route after the previous workspace has unmounted.
export async function launch(lesson:Lesson, signal:AbortSignal, progress:(s:string)=>void){
  const current=useGuide.getState().active;
  if(current&&!confirmDiscard())return false;
  let data:Prepared|undefined;
  if(lesson.dataset){
    const options=defaults(lesson.dataset);
    if(lesson.id==='inside-lenet-5'){
      options.shape=[32,32,1];
      options.border=2;
    }
    data=await loadDataset(options,[],signal,progress);
  }
  signal.throwIfAborted();
  if(current!==useGuide.getState().active)return false;

  const tabs=createExperimentTabs();
  const model=structuredClone(lesson.architecture);
  const edge=lesson.id==='pixels-to-edges';
  const weights=edge?buildWeightsFile(model,[{
    layerId:'conv2d-1',name:'kernel',kind:'kernel',shape:[3,3,1,1],origin:'manual',
    trainable:true,values:filters['Sobel X'],
  }]):null;
  if(data&&lesson.training){
    tabs.sessions.single.store.setState({dataset:data,model:'architect',config:{...lesson.training}});
    if(lesson.pair){
      tabs.switchTo('comparison');
      tabs.sessions.comparison.store.setState({plans:structuredClone(lesson.pair)});
    }
  }
  const sample=data?.splits.val[0];
  const image=data&&sample?preview(sample.pixels,data.recipe):null;
  const project=useProjectStore.getState();
  const input=useInputStore.getState();
  useRuntimeStore.getState().dispose();
  const backup=current?.backup??{
    project:project.project,selectedLayerId:project.selectedLayerId,
    source:input.source,error:input.error,inspection:useRuntimeStore.getState().inspection,
  };
  current?.tabs.dispose();
  useProjectStore.setState({temporary:true});
  project.replaceArchitecture(model);
  const first=lesson.steps[0]?.layer;
  if(first)project.selectLayer(first);
  useRuntimeStore.setState({inspection:weights});
  if(edge||lesson.id==='pooling-tradeoff')input.setSample('blocks');
  else if(image&&sample&&data)input.setUpload(data.manifest.title+' · validation '+data.recipe.classes[sample.label],image,sample.pixels);
  useGuide.setState({active:{lesson,tabs,backup,step:0,completed:[],collapsed:false}});
  return true;
}

export function closeGuide(){
  const current=useGuide.getState().active;
  if(!current||!confirmDiscard())return false;
  const {project,selectedLayerId,source,error,inspection}=current.backup;
  current.tabs.dispose();
  useRuntimeStore.getState().dispose();
  useRuntimeStore.setState({inspection});
  useInputStore.setState(s=>({source,error,revision:s.revision+1}));
  useProjectStore.setState({project,selectedLayerId,temporary:false});
  useGuide.setState({active:null});
  return true;
}
