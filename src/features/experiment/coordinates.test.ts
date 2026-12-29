import {expect,it} from 'vitest';
import {plotX,plotY} from './coordinates';

it('keeps irregular steps proportional and signed updates centered',()=>{
  expect(plotX(0,10)).toBe(68);
  expect(plotX(2,10)-68).toBeCloseTo((plotX(10,10)-68)*.2);
  expect(plotY(0,3,-3)).toBe(72);
  expect(plotY(-3,3,-3)).toBe(130);
  expect(plotY(1,1)).toBe(14);
});
