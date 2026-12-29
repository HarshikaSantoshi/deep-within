import { createInputLayer, createLayerNode, type AddableLayerType } from '../lib/layerDefaults';
import { ARCHITECTURE_PRESETS } from '../lib/presets';
import { digitModel } from '../training/trainer';
import type { Plan } from '../state/experimentSession';
import type { Architecture, ExperimentDefinition, ExperimentStep, LayerNode, TrainingConfig, WorkspaceId } from '../types';

export interface Lesson extends ExperimentDefinition {
  intuition:string;
  objective:string;
  steps:(ExperimentStep & {workspace:WorkspaceId; layer?:string})[];
  dataset:'mnist'|'xor-patches'|null;
  training:TrainingConfig|null;
  pair?:[Plan,Plan];
  assumptions?:string;
}

const step=(workspace:WorkspaceId,title:string,body:string,layer?:string)=>({workspace,title,body,layer});
const now='2026-12-28T00:00:00.000Z';
type Layer=AddableLayerType|[AddableLayerType,Record<string,unknown>];
function stack(name:string,side:number,...parts:Layer[]):Architecture{
  const layers:LayerNode[]=[createInputLayer(side,side,1)];
  for(const part of parts){
    const [type,patch]=typeof part==='string'?[part,{}]:part;
    const layer=createLayerNode(type,layers);
    layers.push({...layer,config:{...layer.config,...patch}} as LayerNode);
  }
  return {schemaVersion:1,id:name.toLowerCase().replaceAll(' ','-'),seed:42,name,layers,createdAt:now,updatedAt:now};
}
function train(epochs:number,fraction:number,learningRate=.003,batchSize=32):TrainingConfig{
  return {dataset:'mnist',epochs,trainSubsetFraction:fraction,learningRate,batchSize,seed:42,optimizer:'adam'};
}
export function pooling(mode:'max'|'mean'|'stride'){
  const reduce:Layer[]=mode==='stride'?[]:[mode==='max'?'maxPool2d':'avgPool2d'];
  const stride=mode==='stride'?2:1;
  return stack('Pooling study',28,['conv2d',{filters:4,strides:[stride,stride]}],'relu',...reduce,'flatten','dense','softmax');
}
function nonlinear(mnist:boolean):Lesson{
  const dataset=mnist?'mnist':'xor-patches';
  const make=(bend:boolean)=>stack(bend?'Hidden ReLU':'Affine stack',mnist?28:16,'flatten',
    ['dense',{units:32}],...(bend?['relu' as const]:[]),['dense',{units:mnist?10:2}],'softmax');
  const training:TrainingConfig={...train(mnist?4:10,mnist?.2:1,.005),dataset};
  const architecture=make(true);
  return {
    id:'why-nonlinearity-matters',title:'Why Nonlinearity Matters',tagline:'Decision boundaries',
    question:'Can a deeper stack of linear layers learn a curved boundary?',
    objective:'Isolate the effect of one hidden activation with matched starting weights.',
    intuition:'Two affine maps collapse into one. W₂(W₁x + b₁) + b₂ still gives linear class boundaries. ReLU changes the slope when a hidden value crosses zero.',
    dataset,architecture,training,focus:'experiment',estimatedMinutes:8,
    pair:[{model:make(false),settings:training},{model:architecture,settings:training}],
    steps:[
      step('experiment','Meet the inputs',mnist?'Browse the digit samples below the comparison. Which strokes might distinguish similar digits?':'Browse the XOR samples below the comparison. The label is Different when exactly one patch is bright. Try separating the four brightness pairs with a single line.'),
      step('experiment','Isolate the bend','Train A then B. Only B has a hidden ReLU. Check the matched tensors and compare validation and held-out accuracy. How large is the measured gap?'),
      step('microscope','Inspect the hinge','Inspect the ReLU curve in the editable B preset. Choose positive and negative inputs. Which have zero derivative? Send trained B to Microscope from Experiment to inspect learned values.','relu-1'),
      step('architect','Change the activation','Replace ReLU with Tanh between the Dense layers. In Experiment reset the comparison after saving results, copy Architect to B and repeat with the same seed.','relu-1'),
    ]};
}

const edge=stack('Filter bench',32,['conv2d',{filters:1,useBias:false}]);
const lenet=ARCHITECTURE_PRESETS.find(p=>p.id==='lenet-5')!.build(now);
const wide=stack('Wide classifier',28,'flatten',['dense',{units:256}],'relu','dense','softmax');
const regular=stack('Wide classifier with dropout',28,'flatten',['dense',{units:256}],'relu',['dropout',{rate:.5}],'dense','softmax');
const small=train(12,.01,.003,10);
const compact=digitModel(42);
const sgd:TrainingConfig={...train(1,.01,.01,10),optimizer:'sgd'};

export const digitAlternative=nonlinear(true);
export const lessons:Lesson[]=[
  {id:'pixels-to-edges',title:'From Pixels to Edges',tagline:'Convolution',
    question:'What makes a filter respond to an edge?',
    objective:'Predict the sign of a convolution from its pixel patch and kernel.',
    intuition:'A filter takes a weighted sum at each location. Opposite signs measure contrast. Positive weights summing to one average nearby pixels.',
    architecture:edge,dataset:null,training:null,focus:'microscope',estimatedMinutes:5,
    steps:[
      step('microscope','Cross a boundary','The Sobel X kernel compares right and left. Move the window from a flat area across a vertical edge. Check the signed sum and reverse the contrast.','conv2d-1'),
      step('microscope','Rotate the detector','Choose Sobel Y above the trace. Compare the same patch. Which direction changes most? Try Gaussian to see how a weighted mean responds.','conv2d-1'),
      step('architect','Edit one coefficient','Choose Sharpen, then edit its center from 5 to 4 in the kernel editor. Compare the output on a uniform patch away from padding. What does the kernel now sum to?','conv2d-1'),
      step('implement','Keep the filter','Select either framework. Find the 3 × 3 kernel layout and export the manual weights alongside the model. Which axes move in PyTorch?'),
    ]},
  nonlinear(false),
  {id:'pooling-tradeoff',title:'The Pooling Tradeoff',tagline:'Spatial resolution',
    question:'How much does a one-pixel shift change a smaller map?',
    objective:'Compare max pooling, averaging and strided convolution at the same output size.',
    intuition:'Max keeps the largest response. Mean spreads influence across a window. Strided convolution samples a learned weighted sum at fewer positions. A shift can move a feature across a window boundary.',
    architecture:pooling('max'),dataset:'mnist',training:train(2,.05),focus:'architect',estimatedMinutes:7,
    steps:[
      step('architect','Count the values','Compare the highlighted output shape and convolution cost for Max, Mean and Strided conv. Where does each variant discard spatial positions?','maxPool2d-1'),
      step('architect','Move the same image','Shift the input right by one pixel. Read the mean absolute difference at corresponding map coordinates. Restore the input and repeat for another reducer.'),
      step('microscope','Inspect a window','Choose Mean or Max. Move the window. Which pixels affect the result? In Architect change pool size to 3 and stride to 1. Check the map size again.'),
      step('experiment','Try classification','Optional. Train the current Architect network on digits. For a paired test copy two variants into A and B, then compare measured time and validation accuracy.'),
    ]},
  {id:'inside-lenet-5',title:'Inside LeNet-5',tagline:'Network anatomy',
    question:'How does a 32 × 32 image become ten scores?',
    objective:'Trace spatial compression and the transition from maps to dense units.',
    intuition:'A valid 5 × 5 filter removes four positions per side dimension. A 2 × 2 pool with stride two halves each dimension. Stacking them expands the image area seen by one unit.',
    assumptions:'Adapted LeNet-5. MNIST uses [0,1] pixels with two zero pixels on each edge. C3 connects every channel. Fixed mean pooling replaces learned subsampling. C5 is Dense(120) after flattening. Tanh, a linear head and Softmax cross-entropy replace the historical scaled nonlinearities and RBF classifier.',
    architecture:lenet,dataset:'mnist',training:train(2,.05,.002,16),focus:'architect',estimatedMinutes:10,
    steps:[
      step('architect','Follow the shapes','Trace 32 → 28 → 14 → 10 → 5 along one spatial axis. Check each receptive field and locate the layer with the most parameters.','conv2d-1'),
      step('microscope','Unroll the final maps','Pick a flat index and trace it back to its row, column and channel. Verify why 5 × 5 × 16 yields 400 inputs to C5.','flatten-1'),
      step('experiment','Train and draw','Train the Architect preset. Try a drawn digit and a validation digit. Compare class probabilities. Would a larger training subset change your prediction?'),
      step('implement','Translate the adaptation','Find the flatten order and Softmax in model code. Inspect the training script to see how cross-entropy consumes logits. Try Max instead of Mean in a fresh run.'),
    ]},
  {id:'learning-to-see',title:'Learning to See',tagline:'End-to-end training',
    question:'Which visual patterns change as a classifier learns?',
    objective:'Connect training curves and learned filters to individual predictions.',
    intuition:'Cross-entropy penalizes low probability on the correct class. Each batch nudges many shared filter weights, changing how the same validation image is represented.',
    architecture:compact,dataset:'mnist',training:train(3,.2,.005),focus:'experiment',estimatedMinutes:8,
    steps:[
      step('experiment','Make a baseline','Start training and pause after a batch. Predict the validation sample and record its class probabilities. Identify the train and validation series.'),
      step('experiment','Watch a feature change','Resume. In Kernel evolution choose an early and late checkpoint, holding the filter fixed. Compare the signed weight changes and the same validation response.'),
      step('experiment','Test your handwriting','Draw two versions of one digit. Compare their class probabilities. Try a smaller learning rate in a new run and compare the loss curves.'),
      step('microscope','Inspect a learned feature','First use Send to Microscope on the completed run. Check the trained parameter counts and inspect a strong response. A direct visit before transfer shows the initial preset.','conv2d-1'),
    ]},
  {id:'when-networks-overfit',title:'When Networks Overfit',tagline:'Generalization',
    question:'Can better training accuracy hide worse generalization?',
    objective:'Measure the training–validation gap and test regularization.',
    intuition:'A wide network can adapt to peculiarities of a small sample. Dropout randomly suppresses hidden values during training and rescales survivors. Evaluation uses the whole layer.',
    architecture:regular,dataset:'mnist',training:small,focus:'experiment',estimatedMinutes:10,
    pair:[{model:wide,settings:small},{model:regular,settings:small}],
    steps:[
      step('experiment','Limit the data','Train A then B on the same 50 images. Both have 256 hidden units. B drops half the hidden values in expectation. Which validation curve tracks training more closely?'),
      step('experiment','Quantify the gap','Compare train minus validation accuracy at the last complete epoch. Training is measured during updates with dropout active in B. Validation is evaluated afterward. Reserve test scores for a final check.'),
      step('microscope','Examine the mask','Switch to training preview and inspect the mask and 1/(1−p) scale. Compare with evaluation mode.','dropout-1'),
      step('experiment','Change one factor','Save results, reset and increase Train samples per trial from 50 to 250. Alternatively insert BatchNorm in Architect and copy to B. What happens to the gap?'),
    ]},
  {id:'following-the-gradient',title:'Following the Gradient',tagline:'Optimization',
    question:'Why can the same gradient produce two different updates?',
    objective:'Follow a derivative from the loss to a single weight and verify its update.',
    intuition:'A gradient measures local sensitivity. SGD multiplies it by the negative learning rate. Adam uses running first and second moments to scale each coordinate.',
    architecture:compact,dataset:'mnist',training:sgd,focus:'experiment',estimatedMinutes:7,
    pair:[{model:compact,settings:sgd},{model:compact,settings:{...sgd,optimizer:'adam'}}],
    steps:[
      step('experiment','Hold the batch fixed','Train A then B. Both start with the same weights, learning rate and batches of ten. Inspect A and select captured step 1.'),
      step('experiment','Walk backward','Under Activation gradients follow logits toward the input. Compare RMS, zeros and distribution widths. Which operations route or block gradient entries?'),
      step('experiment','Verify one update','Choose Parameter gradients and a kernel index. Check Δw ≈ −ηg in A. Inspect the same index at step 1 in B. Compare the stored moments and actual weight change.'),
      step('experiment','Test your prediction','Compare later steps, when the two models may have different gradients. Save results and reset. Halve one learning rate. Which first-step quantities should stay fixed?'),
    ]},
  {id:'build-your-own-cnn',title:'Build Your Own CNN',tagline:'Open laboratory',
    question:'What is the smallest classifier you can justify?',
    objective:'Build, inspect, train and export an editable model across all four workspaces.',
    intuition:'Every design choice changes the next tensor. Keeping the input shape and class count compatible lets you vary feature extraction without changing the task.',
    architecture:stack('My first CNN',28,['conv2d',{filters:4}],'relu','maxPool2d','flatten','dense','softmax'),
    dataset:'mnist',training:train(2,.05),focus:'architect',estimatedMinutes:12,
    steps:[
      step('architect','Design a small stack','Try four or eight filters. Add another convolution before pooling or upload an image. Check that Flatten still feeds ten Dense units and the resource estimate fits.','conv2d-1'),
      step('microscope','Check the arithmetic','Find a convolution patch and verify its sum, then follow a value through ReLU and pooling. Which information is lost?','conv2d-1'),
      step('experiment','Train your design','Use Current Architect. Compare validation and training loss, then try a digit or an uploaded image. Use Open trained model in Implement to carry the learned weights.'),
      step('implement','Make it portable','Check the parameter source. Export architecture and weights separately, or download the complete model from Experiment. Compare how both frameworks arrange channels.'),
    ]},
];
