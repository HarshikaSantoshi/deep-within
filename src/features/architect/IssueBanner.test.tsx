import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it } from 'vitest';
import type { ShapeIssue } from '../../types';
import { createStarterProject } from '../../lib/starterProject';
import { useProjectStore } from '../../state/projectStore';
import { IssueBanner } from './IssueBanner';

const errorIssue: ShapeIssue = {
  code: 'DENSE_REQUIRES_RANK1',
  severity: 'error',
  layerId: 'dense-1',
  message: 'Dense requires a rank-1 input, but received rank-4.',
};

const warningIssue: ShapeIssue = {
  code: 'SOFTMAX_NOT_LAST',
  severity: 'warning',
  layerId: 'softmax-1',
  message: 'Softmax is not the last layer.',
};

beforeEach(() => {
  useProjectStore.setState({
    project: createStarterProject('2026-12-25T00:00:00.000Z'),
    selectedLayerId: 'conv2d-1',
  });
});

describe('IssueBanner', () => {
  it('renders nothing when there are no issues', () => {
    const { container } = render(<IssueBanner issues={[]} />);
    expect(container.querySelector('.issue-banner')).toBeNull();
  });

  it('summarises errors and lists each issue with its layer chip', async () => {
    const user = userEvent.setup();
    render(<IssueBanner issues={[errorIssue, warningIssue]} />);

    const banner = screen.getByRole('status', { name: 'Validation issues' });
    expect(banner).toHaveClass('has-errors');
    expect(screen.getByText(/1 issue to resolve before execution/i)).toBeInTheDocument();
    expect(screen.getByText('DENSE_REQUIRES_RANK1')).toBeInTheDocument();
    expect(screen.getByText(errorIssue.message)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Dense 1' })).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Dense 1' }));
    expect(useProjectStore.getState().selectedLayerId).toBe('dense-1');
  });

  it('uses warning styling when only warnings are present', () => {
    render(<IssueBanner issues={[warningIssue]} />);

    const banner = screen.getByRole('status', { name: 'Validation issues' });
    expect(banner).toHaveClass('has-warnings');
    expect(banner).not.toHaveClass('has-errors');
    expect(screen.getByText(/1 advisory warning/i)).toBeInTheDocument();
  });
});
