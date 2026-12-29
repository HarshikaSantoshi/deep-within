import type { Architecture, Project } from '../types';
import { createInputLayer, createLayerNode, type AddableLayerType } from './layerDefaults';

const STARTER_SEQUENCE: readonly AddableLayerType[] = [
  'conv2d',
  'relu',
  'maxPool2d',
  'conv2d',
  'relu',
  'maxPool2d',
  'flatten',
  'dense',
  'softmax',
];

export function createStarterArchitecture(now = new Date().toISOString()): Architecture {
  const layers = [createInputLayer(32, 32, 3)];
  for (const type of STARTER_SEQUENCE) {
    layers.push(createLayerNode(type, layers));
  }
  return {
    schemaVersion: 1,
    id: 'starter-cnn',
    name: 'Starter CNN',
    description: 'A compact convolutional classifier for exploring real feature maps.',
    seed: 42,
    layers,
    createdAt: now,
    updatedAt: now,
  };
}

export function createStarterProject(now = new Date().toISOString()): Project {
  const architecture = createStarterArchitecture(now);
  return {
    schemaVersion: 1,
    id: 'project-starter',
    name: architecture.name,
    architecture,
    createdAt: now,
    updatedAt: now,
  };
}
