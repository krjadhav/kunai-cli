# Kunai

I’ve been fascinated with on-device models for a couple of years now. The better open weight models, including some that inference on regular, higher-end consumer hardware at tolerable speeds, are now reliable enough to handle simpler programming tasks. This requires a coding harness, but so far this year I’ve been disappointed by all the harness offerings. For inexplicable reasons most are built with web stacks, and consume enormous amounts of memory. At its core a coding harness is essentially curl glued to popen(). This should not require gigabytes of RAM. So I built my own: Kunai. It’s written in Rust, with a headless CLI and a native GPUI window that share the same engine.

![Planned Kunai GPUI layout with the transcript and prompt in the center](docs/gpui-mockup.svg)

Note that Kunai comes with no model built-in. You’re expected to supply that yourself, such as with llama.cpp, a workplace on-prem model, OpenRouter, Anthropic API, OpenAI API, etc.

For those unfamiliar with coding harnesses: In a chat interface you and the AI take turns writing messages to each other. A coding harness extends this concept, allowing an AI to “talk” to tools offered by the harness. Tools “reply” with their outputs. A tool might read or write a file, or run a shell command. An AI will go from tool call to tool call on its own, looping on the results. Such an AI is called an agent.

The headless engine runs in a terminal, over SSH, or in the background. With a little extra setup, Kunai can also run a session as a Temporal workflow. If the worker stops, its replacement rebuilds the transcript from workflow history and picks up after the last completed activity. You can watch the session with `kunai-workflow serve`.

![Durable session state rendered by kunai-workflow serve](docs/durable-sessions.png)

The planned Temporal tab shows the same session as a graph of model turns and tool calls.

![Planned Temporal workflow panel in Kunai](docs/temporal-graph-mockup.svg)

### Configuration

The CLI takes its configuration on the command line. A typical configuration for a model served locally by Ollama may look like:

```sh
cargo run -p kunai-cli -- --root . --provider openai \
  --base-url http://localhost:11434/v1 --model gemma4:e2b \
  --prompt "List the files in this workspace."
```

For a hosted endpoint, set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` to match the provider. To try the tool loop before connecting a model, run the scripted demo. It creates and reads back `hello.rs` in a temporary workspace.

```sh
cargo run -p kunai-cli -- --root "$(mktemp -d)" --provider stub --script-demo \
  --prompt "Create a hello module."
```

### Passive Rendering

A coding harness spends much of its time waiting on the model or a tool. The GPUI window runs the agent on a separate thread. While a session is running, the window checks for events every 120 milliseconds and updates the transcript when one arrives.

### Never wait forever

The harness itself plows through intermittent errors, trying its best to drive the agent to complete its task. Model requests time out after five minutes. The provider retries network errors, rate limits, and server errors with backoff. A failed tool call goes back to the model so it can try again. The CLI limits a session to 16 model turns by default. You can change that with `--max-turns`.

### The usual features

Kunai can list directories, search file contents, and read, write, or edit files under the session root. The CLI saves the transcript under `.kunai/sessions/`. Pass `--allow-bash` if you also want the agent to run shell commands.

Like all harnesses, the permissions system will not stop a malicious agent. Agents are writing and running programs on your computer, and so can ultimately access everything the harness can access. Permissions are about gently reminding the agent of your wishes, and catching simple mistakes. Kunai’s file tools check paths against the workspace root. Once you enable Bash, commands run with your user account’s permissions. If you want to lock an agent out, you have to restrict the harness itself, putting it in a container or on a Raspberry Pi, at the usual cost of inconvenience or cutting off useful resources.

### Build and test

From the repository root, use Cargo to build the headless CLI and run the agent loop integration tests.

```sh
cargo build --release -p kunai-cli
cargo test -p kunai-core --test agent_loop
```

The CLI binary is `target/release/kunai`. Run `target/release/kunai --help` for the full set of options. The desktop client in `crates/kunai-gpui` is still in development.

### Run a durable session

With the Temporal CLI installed, start a local development server in one terminal.

```sh
temporal server start-dev --namespace kunai
```

In a second terminal, run the scripted session. The command prints a workflow ID and exits when the session finishes.

```sh
cargo run -p kunai-temporal -- run --root "$(mktemp -d)" --script-demo \
  --prompt "Create a hello module."
```

To browse sessions, run the viewer and open `http://127.0.0.1:8787`. To inspect a running session from the terminal, use `cargo run -p kunai-temporal -- status --id <workflow-id>`.

```sh
cargo run -p kunai-temporal -- serve --port 8787
```

### Measure memory use

On macOS, build the release CLI as shown above, then run the memory benchmark against the scripted provider. It samples resident memory across the CLI’s process tree and writes the samples and summary under `bench/results/`.

```sh
python3 bench/bench.py run kunai-cli-active-stub --repeats 3
```
