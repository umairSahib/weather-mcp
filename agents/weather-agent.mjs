import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import OpenAI from "openai";
import readline from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";

const MCP_SERVER_COMMAND = process.env.MCP_SERVER_COMMAND || "node";
const MCP_SERVER_ARGS = process.env.MCP_SERVER_ARGS
  ? process.env.MCP_SERVER_ARGS.split(" ").filter(Boolean)
  : ["/home/zeeshan/weather-mcp/build/index.js"];

function getLlmConfig() {
  const provider = (process.env.AGENT_PROVIDER || "ollama").toLowerCase();

  if (provider === "openai") {
    return {
      provider,
      baseURL: process.env.OPENAI_BASE_URL || "https://api.openai.com/v1",
      apiKey: process.env.OPENAI_API_KEY,
      model: process.env.OPENAI_MODEL || "gpt-4o-mini",
    };
  }

  if (provider === "openrouter") {
    return {
      provider,
      baseURL: process.env.OPENROUTER_BASE_URL || "https://openrouter.ai/api/v1",
      apiKey: process.env.OPENROUTER_API_KEY,
      model: process.env.OPENROUTER_MODEL || "openai/gpt-4o-mini",
    };
  }

  return {
    provider: "ollama",
    baseURL: process.env.OLLAMA_BASE_URL || "http://127.0.0.1:11434/v1",
    apiKey: process.env.OLLAMA_API_KEY || "ollama",
    model: process.env.OLLAMA_MODEL || "llama3.1:8b",
  };
}

function requireApiKeyIfNeeded(config) {
  if (config.provider === "ollama") return;
  if (!config.apiKey) {
    const keyName = config.provider === "openrouter" ? "OPENROUTER_API_KEY" : "OPENAI_API_KEY";
    throw new Error(`Missing ${keyName}. Set it in your environment.`);
  }
}

function toolText(result) {
  const chunks = result?.content ?? [];
  const textParts = chunks
    .filter((item) => item?.type === "text" && typeof item.text === "string")
    .map((item) => item.text.trim())
    .filter(Boolean);
  return textParts.join("\n\n");
}

async function getQueryFromCli() {
  const fromArgs = process.argv.slice(2).join(" ").trim();
  if (fromArgs) return fromArgs;

  const rl = readline.createInterface({ input, output });
  try {
    return (await rl.question("Ask weather-expert (example: weather in Lahore): ")).trim();
  } finally {
    rl.close();
  }
}

async function callMcpTool(client, name, args) {
  console.log(`[debug] MCP tool call -> ${name}`, args);
  const result = await client.callTool({
    name,
    arguments: args,
  });
  const text = toolText(result);
  console.log("[debug] MCP tool response ->", text || "(empty)");
  return { result, text };
}

function buildSystemPrompt() {
  return [
    "You are weather-expert, an AI assistant that can call tools.",
    "Your goal: decide whether to call a tool or answer directly.",
    "If the user asks for weather/current temperature/forecast by city, call get_weather with the city name.",
    "If the question is not about weather, answer directly without tool calls.",
    "When a tool result is available, summarize clearly and briefly.",
  ].join(" ");
}

function getToolSpecsForLlm() {
  return [
    {
      type: "function",
      function: {
        name: "get_weather",
        description:
          "Get current weather for a city. Use this whenever user asks weather, temperature, or forecast for a city.",
        parameters: {
          type: "object",
          properties: {
            city: {
              type: "string",
              description: "City name such as Lahore, Karachi, New York, London",
            },
          },
          required: ["city"],
          additionalProperties: false,
        },
      },
    },
  ];
}

function isWeatherIntent(query) {
  const q = query.toLowerCase();
  const weatherKeywords = [
    "weather",
    "temperature",
    "forecast",
    "rain",
    "sunny",
    "cloudy",
    "humidity",
    "wind",
    "climate",
  ];
  return weatherKeywords.some((keyword) => q.includes(keyword));
}

async function run() {
  const query = await getQueryFromCli();
  if (!query) {
    console.error('Please provide a query. Example: node "agents/weather-agent.mjs" "weather in Lahore"');
    process.exit(1);
  }

  const llmConfig = getLlmConfig();
  requireApiKeyIfNeeded(llmConfig);
  const llm = new OpenAI({
    baseURL: llmConfig.baseURL,
    apiKey: llmConfig.apiKey,
  });
  const client = new Client(
    { name: "weather-expert-agent", version: "1.0.0" },
    { capabilities: {} },
  );

  const transport = new StdioClientTransport({
    command: MCP_SERVER_COMMAND,
    args: MCP_SERVER_ARGS,
    stderr: "inherit",
  });

  try {
    console.log(`[debug] LLM provider=${llmConfig.provider}, model=${llmConfig.model}`);
    console.log(`[debug] MCP server command=${MCP_SERVER_COMMAND} ${MCP_SERVER_ARGS.join(" ")}`);
    await client.connect(transport);

    const messages = [
      { role: "system", content: buildSystemPrompt() },
      { role: "user", content: query },
    ];
    const weatherIntent = isWeatherIntent(query);
    console.log(`[debug] intent detection -> weatherIntent=${weatherIntent}`);

    const firstPass = await llm.chat.completions.create({
      model: llmConfig.model,
      messages,
      tools: weatherIntent ? getToolSpecsForLlm() : undefined,
      tool_choice: weatherIntent ? "auto" : "none",
      temperature: 0.2,
    });

    const assistantMessage = firstPass.choices[0]?.message;
    const toolCalls = assistantMessage?.tool_calls || [];

    if (toolCalls.length === 0) {
      console.log("[debug] LLM decision -> direct response (no tool call)");
      console.log("\nweather-expert:\n");
      console.log(assistantMessage?.content || "No response.");
      return;
    }

    console.log("[debug] LLM decision -> tool call required");
    messages.push({
      role: "assistant",
      content: assistantMessage.content || "",
      tool_calls: toolCalls,
    });

    for (const call of toolCalls) {
      if (call.type !== "function") continue;
      const toolName = call.function.name;
      const parsedArgs = call.function.arguments ? JSON.parse(call.function.arguments) : {};
      const { text } = await callMcpTool(client, toolName, parsedArgs);

      messages.push({
        role: "tool",
        tool_call_id: call.id,
        content: text || "Tool returned no text.",
      });
    }

    const finalPass = await llm.chat.completions.create({
      model: llmConfig.model,
      messages,
      temperature: 0.2,
    });

    const finalText = finalPass.choices[0]?.message?.content || "No final response.";
    console.log("\nweather-expert:\n");
    console.log(finalText);
  } catch (error) {
    console.error("weather-expert fallback: unable to fetch weather right now.");
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  } finally {
    await transport.close();
  }
}

run();
