# How to run

First you will need a js package manager (npm/pnpm/deno/bun) - `bun` recommended

```bash
bun install
bun run dev --port 8090
```

This will start listening for incoming browser connections from `localhost:8090`.
This also needs the API server to be runnning on port 5173.