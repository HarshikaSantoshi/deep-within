import { z } from 'zod';

/**
 * Python code generation types. Architecture export (architecture JSON /
 * generated model code) and trained-weight export (weights JSON) are separate
 * artifacts; generated code never embeds fabricated weights.
 */

export const codegenTargetSchema = z.enum(['pytorch', 'keras']);
export type CodegenTarget = z.infer<typeof codegenTargetSchema>;

export const codegenModeSchema = z.enum(['model', 'training']);
export type CodegenMode = z.infer<typeof codegenModeSchema>;

export const codegenOptionsSchema = z.strictObject({
  target: codegenTargetSchema,
  mode: codegenModeSchema,
  /** Optional Python class / module stem; defaults are target-specific. */
  className: z
    .string()
    .regex(/^[A-Za-z_][A-Za-z0-9_]*$/, 'Class names must be valid Python identifiers.')
    .optional(),
});
export type CodegenOptions = z.infer<typeof codegenOptionsSchema>;

export interface GeneratedFile {
  path: string;
  language: 'python';
  content: string;
}

export interface CodegenIssue {
  code: string;
  message: string;
  layerId?: string;
}

export interface CodegenResult {
  target: CodegenTarget;
  mode: CodegenMode;
  files: GeneratedFile[];
  warnings: CodegenIssue[];
}
