import { create } from 'zustand';
import type { Lesson } from '../experiments/lessons';
import type { WeightsFile } from '../types';
import type { ExperimentTabs } from './experimentSession';
import type { InputSource } from './inputStore';
import type { ProjectState } from './projectStore';

interface Guide {
  lesson:Lesson;
  tabs:ExperimentTabs;
  step:number;
  completed:number[];
  collapsed:boolean;
  backup:Pick<ProjectState,'project'|'selectedLayerId'> & {
    source:InputSource;
    error:string|null;
    inspection:WeightsFile|null;
  };
}

// Only type imports here. Opening the landing route must not load TF.js.
export const useGuide=create<{active:Guide|null}>(()=>({active:null}));

export function updateGuide(patch:Partial<Pick<Guide,'step'|'completed'|'collapsed'>>){
  const {active}=useGuide.getState();
  if(active)useGuide.setState({active:{...active,...patch}});
}
