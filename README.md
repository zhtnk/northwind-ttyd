# Northwind-ttyd

This is my attempt to build a “talk to your data” solution using duct tape, LangChain, and the Northwind
database.

## Installation:

You can get Northwind database for Postgres [here](https://github.com/pthom/northwind_psql)

After database setup, run the following:

```bash
uv sync

cp .env.example .env
```

Put your OpenAI API key and DB URI into `.env` file.

If you want to run simple console agent:

```bash
ttyd-agent
```

If you want to run API:

- Set up LangFuse using [instructions](https://langfuse.com/self-hosting/deployment/docker-compose)
- Run the following:

  ```bash
  ttyd-api
  ```