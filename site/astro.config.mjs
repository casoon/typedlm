// @ts-check
import casoonPages from '@casoon/pages-theme';
import { defineConfig } from 'astro/config';

// Project page: https://casoon.github.io/typedlm/ — `base` is the GitHub Pages path.
export default defineConfig({
  site: 'https://casoon.github.io/typedlm',
  base: '/typedlm/',
  integrations: [
    casoonPages({
      name: 'TypedLM',
      casoon: { path: '/ki-automatisierung/', label: 'KI-Automatisierung' },
      description: 'Typed, testable LLM programs for Rust: typed contracts, validated answers, evaluation.',
      tagline: 'Typed, testable LLM programs in Rust',
      repo: 'casoon/typedlm',
      license: 'MIT',
      packages: [
        { label: 'crates.io', href: 'https://crates.io/crates/typedlm' },
        { label: 'docs.rs', href: 'https://docs.rs/typedlm' },
      ],
      mdxComponents: './src/mdx-components.ts',
      docsGroups: {
        'getting-started': 'Getting started',
        guides: 'Guides',
        concepts: 'Concepts',
        project: 'Project',
      },
    }),
  ],
});
