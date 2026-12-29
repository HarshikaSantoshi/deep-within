import { execFileSync } from 'node:child_process';

const args = process.argv.slice(2);
if (args.some(arg => arg !== '--forward-only')) throw Error('Usage: npm run verify:codegen [-- --forward-only]');
execFileSync(process.execPath, ['node_modules/vitest/vitest.mjs','run','--maxWorkers=1','src/codegen/generate.test.ts','src/training/classification.test.ts'], {
  stdio: 'inherit',
  env: { ...process.env, DW_VERIFY_CODEGEN: '1', DW_FORWARD_ONLY: args.includes('--forward-only') ? '1' : '0' },
});
