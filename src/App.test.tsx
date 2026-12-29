import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import App from './App';

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <App />
    </MemoryRouter>,
  );
}

describe('App routing and landing page', () => {
  it('renders the product name and tagline as the primary heading', () => {
    renderAt('/');

    const heading = screen.getByRole('heading', { level: 1 });
    expect(heading).toHaveTextContent(/deep learning,\s*made visible\./i);
  });

  it('links to Architect and offers all ten test digits', () => {
    renderAt('/');

    const link = screen.getByRole('link', { name: /open the architect workspace/i });
    expect(link).toHaveAttribute('href', '/architect');
    expect(screen.getAllByRole('button',{name:/Test digit/})).toHaveLength(10);
  });

  it('announces the live forward pass while the checkpoint loads', () => {
    renderAt('/');

    expect(screen.getByRole('status')).toHaveTextContent(/computing/i);
  });

  it('redirects unknown routes back to the landing page', () => {
    renderAt('/does-not-exist');

    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent(
      /deep learning,\s*made visible\./i,
    );
  });
});
