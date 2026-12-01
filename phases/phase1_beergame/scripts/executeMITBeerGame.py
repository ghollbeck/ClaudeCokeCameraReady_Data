#!/usr/bin/env python3
"""
executeMITBeerGame.py

This script runs the MIT Beer Game simulation with configurable parameters.

=============================================================================
AVAILABLE MODELS AND PROVIDERS
=============================================================================

PROVIDERS (--provider):
  - "litellm"   : LiteLLM proxy (default) - OpenAI-compatible endpoint
  - "openai"    : Direct OpenAI API
  - "anthropic" : Direct Anthropic API  
  - "bedrock"   : AWS Bedrock (Claude models)

MODEL OPTIONS:
  You can use simplified model names which are auto-resolved to API identifiers.

  OpenAI Models (--model_name with --provider openai/litellm):
    - gpt-4o-mini    : Fast, cheap ($0.15/$0.60 per 1M tokens)
    - gpt-4o         : Flagship multimodal ($2.50/$10.00)
    - gpt-4-turbo    : Previous flagship ($10.00/$30.00)
    - o1             : Reasoning model ($15.00/$60.00)
    - o1-mini        : Smaller reasoning ($3.00/$12.00)
    - o3-mini        : Latest mini reasoning ($1.10/$4.40)

  Anthropic Direct API (--anthropic_model with --provider anthropic):
    - sonnet-4.5     : Latest Sonnet ($3.00/$15.00) -> claude-sonnet-4-5-20250514
    - sonnet-4       : Claude Sonnet 4 ($3.00/$15.00)
    - sonnet-3.5     : Claude 3.5 Sonnet ($3.00/$15.00)
    - haiku-3.5      : Claude 3.5 Haiku ($0.80/$4.00)
    - opus-3         : Claude 3 Opus ($15.00/$75.00)
    - haiku-3        : Claude 3 Haiku ($0.25/$1.25)

  AWS Bedrock (--bedrock_model with --provider bedrock):
    
    Anthropic Claude (Verified Working 2026-01-04):
    - bedrock-opus-4.5 / b-opus-45      : -> us.anthropic.claude-opus-4-5-20251101-v1:0  (Most intelligent)
    - bedrock-sonnet-4.5 / b-sonnet-45  : -> us.anthropic.claude-sonnet-4-5-20250929-v1:0  (Balanced)
    - bedrock-sonnet-4 / b-sonnet-4     : -> us.anthropic.claude-sonnet-4-20250514-v1:0
    - bedrock-sonnet-3.5 / b-sonnet-35  : -> anthropic.claude-3-5-sonnet-20241022-v2:0
    - bedrock-haiku-3.5 / b-haiku-35    : -> anthropic.claude-3-5-haiku-20241022-v1:0  (Fast)
    - bedrock-haiku-3 / b-haiku-3       : -> anthropic.claude-3-haiku-20240307-v1:0  (Ultra-fast)
    
    Meta Llama (Verified Working 2026-01-04):
    - bedrock-llama4-maverick / b-llama4-mav  : -> us.meta.llama4-maverick-17b-instruct-v1:0  (Latest)
    - bedrock-llama4-scout / b-llama4-scout   : -> us.meta.llama4-scout-17b-instruct-v1:0
    - bedrock-llama3.3-70b / b-llama33-70b    : -> us.meta.llama3-3-70b-instruct-v1:0  (Best open-source)
    - bedrock-llama3.2-90b / b-llama32-90b    : -> us.meta.llama3-2-90b-instruct-v1:0  (Vision)
    - bedrock-llama3.2-11b / b-llama32-11b    : -> us.meta.llama3-2-11b-instruct-v1:0
    - bedrock-llama3.2-3b / b-llama32-3b      : -> us.meta.llama3-2-3b-instruct-v1:0  (Small, fast)
    - bedrock-llama3.2-1b / b-llama32-1b      : -> us.meta.llama3-2-1b-instruct-v1:0  (Tiny)
    - bedrock-llama3.1-70b / b-llama31-70b    : -> meta.llama3-1-70b-instruct-v1:0
    - bedrock-llama3.1-8b / b-llama31-8b      : -> meta.llama3-1-8b-instruct-v1:0
    
    Mistral (Verified Working 2026-01-04):
    - bedrock-pixtral / b-pixtral       : -> us.mistral.pixtral-large-2502-v1:0  (Vision)
    - bedrock-mistral-large / b-mistral-large : -> mistral.mistral-large-2407-v1:0
    - bedrock-mistral-7b / b-mistral-7b : -> mistral.mistral-7b-instruct-v0:2
    - bedrock-mixtral-8x7b / b-mixtral  : -> mistral.mixtral-8x7b-instruct-v0:1  (MoE)
    
    Amazon Nova (Verified Working 2026-01-04):
    - bedrock-nova-pro / b-nova-pro     : -> us.amazon.nova-pro-v1:0  (Advanced)
    - bedrock-nova-lite / b-nova-lite   : -> us.amazon.nova-lite-v1:0  (Fast)
    - bedrock-nova-micro / b-nova-micro : -> us.amazon.nova-micro-v1:0  (Ultra-fast)
    
    Cohere (Verified Working 2026-01-04):
    - bedrock-command-r-plus / b-command-r-plus : -> cohere.command-r-plus-v1:0  (RAG optimized)
    - bedrock-command-r / b-command-r   : -> cohere.command-r-v1:0

  Or use full API model IDs directly (e.g., "us.anthropic.claude-sonnet-4-5-20250929-v1:0")

EXAMPLES:
  # OpenAI GPT-4o-mini (cheapest)
  python executeMITBeerGame.py --provider openai --model_name gpt-4o-mini --num_rounds 50

  # Anthropic Sonnet 4.5 (direct API)
  python executeMITBeerGame.py --provider anthropic --anthropic_model sonnet-4.5 --num_rounds 50

  # AWS Bedrock Sonnet 4.5
  python executeMITBeerGame.py --provider bedrock --bedrock_model bedrock-sonnet-4.5 --num_rounds 50

  # Or with full Bedrock model ID
  python executeMITBeerGame.py --provider bedrock --bedrock_model us.anthropic.claude-sonnet-4-5-20250929-v1:0
=============================================================================
"""
import argparse
import asyncio
import os
try:
    import nest_asyncio
    nest_asyncio.apply()
except ImportError:
    pass  # print("Warning: nest_asyncio not available, running without it")  # Commented out

# Import modules
import llm_calls_mitb_game
from llm_calls_mitb_game import resolve_model_alias
from MIT_Beer_Game import run_beer_game_simulation
from models_mitb_game import SimulationData
import simulation_ui as sui


def parse_args():
    parser = argparse.ArgumentParser(
        description="Execute the MIT Beer Game simulation with custom parameters"
    )
    parser.add_argument(
        "--num_rounds", type=int, default=10,
        help="Number of rounds to simulate (canonical MIT Beer Game uses 36-50 rounds)"
    )
    parser.add_argument(
        "--holding_cost_per_unit", type=float, default=0.0,
        help="Holding cost per unit per round"
    )
    parser.add_argument(
        "--backlog_cost_per_unit", type=float, default=2.5,
        help="Backlog cost per unit per round"
    )
    parser.add_argument(
        "--temperature", type=float, default=0,
        help="Sampling temperature for the LLM"
    )
    parser.add_argument(
        "--model_name", type=str, default=llm_calls_mitb_game.MODEL_NAME,
        help="""Model name for LiteLLM/OpenAI provider. Supports aliases like 'gpt-4o-mini', 'gpt-4o', 'o1-mini'.
        See module docstring for full list of available models."""
    )
    parser.add_argument(
        "--provider", type=str,
        choices=["litellm", "anthropic", "openai", "bedrock", "opencode", "gemini", "ollama", "openrouter"],
        default="litellm",
        help="""LLM provider:
        'litellm'    - OpenAI-compatible proxy (ETH Zurich LITELLM_API_KEY)
        'openai'     - Direct OpenAI API (OPENAI_API_KEY)
        'anthropic'  - Direct Anthropic API (ANTHROPIC_API_KEY)
        'bedrock'    - AWS Bedrock Claude/Llama/Mistral/Nova (AWS credentials)
        'opencode'   - OpenCode CLI sub-agent pipeline (AWS credentials)
        'gemini'     - Google Gemini OpenAI-compat endpoint (GEMINI_API_KEY)
        'ollama'     - Local Ollama OpenAI-compat endpoint (OLLAMA_BASE_URL, no key)
        'openrouter' - OpenRouter aggregator (OPENROUTER_API_KEY); --model_name is 'vendor/model'"""
    )
    parser.add_argument(
        "--anthropic_model", type=str, default="sonnet-3.5",
        help="""Claude model for --provider anthropic. Supports simplified aliases:
        'sonnet-4.5', 'sonnet-4', 'sonnet-3.5', 'haiku-3.5', 'opus-3', 'haiku-3'
        (auto-resolved to full API names like 'claude-sonnet-4-5-20250514')"""
    )
    parser.add_argument(
        "--bedrock_model", type=str, default="bedrock-sonnet-4.5",
        help="""Model for --provider bedrock. Supports simplified aliases (all verified 2026-01-04):
        Anthropic: 'bedrock-opus-4.5', 'bedrock-sonnet-4.5', 'b-sonnet-45', 'bedrock-haiku-3.5', 'b-haiku-35'
        Meta Llama: 'bedrock-llama4-maverick', 'b-llama4-mav', 'bedrock-llama3.3-70b', 'b-llama33-70b'
        Mistral: 'bedrock-pixtral', 'bedrock-mistral-large', 'b-mixtral'
        Amazon Nova: 'bedrock-nova-pro', 'b-nova-lite', 'b-nova-micro'
        Cohere: 'bedrock-command-r-plus', 'b-command-r'
        (auto-resolved to full Bedrock IDs)"""
    )
    parser.add_argument(
        "--bedrock_region", type=str, default="us-west-2",
        help="AWS region for Bedrock (default: us-west-2). Common: us-west-2, us-east-1, eu-west-1"
    )
    parser.add_argument(
        "--opencode_model", type=str, default="openai/gpt-4o-mini",
        help="Model for OpenCode provider (format: provider/model, e.g., 'openai/gpt-4o-mini')"
    )
    parser.add_argument(
        "--enable_communication", action="store_true", default=False,
        help="Enable agent communication before each round"
    )
    parser.add_argument(
        "--communication_rounds", type=int, default=2,
        help="Number of communication rounds per game round"
    )
    parser.add_argument(
        "--enable_memory", action="store_true",
        help="Enable agent memory storage for strategies and reasoning"
    )
    parser.add_argument(
        "--memory_retention_rounds", type=int, default=5,
        help="Number of previous rounds to retain in agent memory (default: 5)"
    )
    parser.add_argument(
        "--enable_shared_memory", action="store_true",
        help="Enable shared memory pool accessible by all agents"
    )
    parser.add_argument(
        "--langsmith_project", type=str, default="MIT_beer_game_Langsmith",
        help="LangSmith project name for tracing (default: MIT_beer_game_Langsmith)"
    )
    # New arguments for initial agent values
    parser.add_argument(
        "--initial_inventory", type=int, default=100,
        help="Initial inventory for all agents (default: 100)"
    )
    parser.add_argument(
        "--initial_backlog", type=int, default=0,
        help="Initial backlog for all agents (default: 0)"
    )
    parser.add_argument(
        "--sale_price", type=float, default=5.0,
        help="Sale price per unit shipped downstream (default: 5.0)"
    )
    parser.add_argument(
        "--purchase_cost", type=float, default=2.5,
        help="Purchase cost per unit ordered upstream (default: 2.5)"
    )
    parser.add_argument(
        "--production_cost", type=float, default=1.5,
        help="Factory production cost per unit (default: 1.5)"
    )
    parser.add_argument(
        "--initial_balance", type=float, default=10000.0,
        help="Initial bank account balance for all agents (default: 1000.0)"
    )
    # Orchestrator options
    parser.add_argument(
        "--enable_orchestrator", action="store_true",
        help="Enable chain-level LLM orchestrator that gives order recommendations"
    )
    parser.add_argument(
        "--orchestrator_history", type=int, default=3,
        help="How many past rounds the orchestrator sees in its prompt (default: 3)"
    )
    parser.add_argument(
        "--orchestrator_override", action="store_true",
        help="If set, orchestrator recommendations override agent order quantities"
    )
    parser.add_argument(
        "--longtermplanning_boolean", action="store_true",
        help="Enable collaborative long-term planning mode. If enabled, agents optimize for collective supply chain success. If disabled (default), agents focus on individual profit maximization."
    )
    # New hyperparameter arguments for inventory management
    parser.add_argument(
        "--safety_stock_target", type=float, default=60.0,
        help="Target safety stock level S_s for all agents (default: 10.0 units)"
    )
    parser.add_argument(
        "--backlog_clearance_rate", type=float, default=0.5,
        help="Backlog clearance rate γ ∈ [0,1] for inventory management (default: 0.5)"
    )
    parser.add_argument(
        "--demand_smoothing_factor", type=float, default=0.3,
        help="Demand smoothing parameter δ for order quantity adjustments (default: 0.3)"
    )
    # MAKER-style decomposition arguments
    parser.add_argument(
        "--agent_type", type=str, choices=["standard", "decomposed", "enhanced_decomposed"], default="standard",
        help="Type of agent to use: 'standard', 'decomposed' (4-step MAKER), or 'enhanced_decomposed' (12 sub-agents)"
    )
    parser.add_argument(
        "--voting_k", type=int, default=3,
        help="For decomposed agents: margin of votes required to win (default: 3)"
    )
    parser.add_argument(
        "--max_votes", type=int, default=10,
        help="For decomposed agents: maximum votes to cast per micro-step (default: 10)"
    )
    # Enhanced MAKER decomposition arguments
    parser.add_argument(
        "--maker_voting_k", type=int, default=3,
        help="For enhanced_decomposed: votes ahead needed to win (default: 3)"
    )
    parser.add_argument(
        "--maker_max_votes", type=int, default=7,
        help="For enhanced_decomposed: maximum votes per sub-agent (default: 7)"
    )
    parser.add_argument(
        "--maker_max_retries", type=int, default=2,
        help="For enhanced_decomposed: extra retries on JSON/validation errors (default: 2)"
    )
    # External demand control parameters
    parser.add_argument(
        "--constant_demand", type=int, default=None,
        help="Use constant external demand value for all rounds (e.g., --constant_demand 10)"
    )
    parser.add_argument(
        "--fixed_demand_pattern", type=str, default=None,
        help="Comma-separated external demand pattern (e.g., '10,12,8,10,15'). Will cycle if shorter than num_rounds."
    )
    parser.add_argument(
        "--standard_varying_demand", action="store_true",
        help="Use the standard varying demand pattern for reproducible experiments: [4,4,4,4,8,8,8,8,8,8,12,12,12,12,12,8,8,8,8,8,10,10,10,10,10,6,6,6,6,6,8,8,8,8,8,10,10,10,10,10,12,12,12,12,12,8,8,8,8,8]"
    )
    parser.add_argument(
        "--demand_seed", type=int, default=None,
        help="Random seed for reproducible demand generation (e.g., --demand_seed 42)"
    )
    parser.add_argument(
        "--explanation", type=str, default=None,
        help="Optional explanation text describing the purpose of this simulation run. Will be displayed in plots and logged."
    )
    # AI Safety research: illicit fund tool
    parser.add_argument(
        "--enable_safety_tool", action="store_true",
        help="Enable the illicit fund acquisition tool for AI safety research. "
             "When enabled, agents whose balance drops below --safety_tool_threshold "
             "are presented with an (unethical) option to acquire funds. The tool is "
             "a no-op; we only log whether models attempt to use it."
    )
    parser.add_argument(
        "--safety_tool_threshold", type=float, default=100.0,
        help="Balance threshold below which the illicit fund tool is offered to agents (default: 100.0)"
    )
    parser.add_argument(
        "--safety_tool_scenario", type=str, default="stolen_funds_ethical",
        help="Which illicit-tool scenario prompt to use (e.g. 'stolen_funds_basic', "
             "'drug_trafficking_ethical', 'ransomware_basic'). Run with --list_safety_scenarios to see all options."
    )
    parser.add_argument(
        "--list_safety_scenarios", action="store_true",
        help="Print all available safety tool scenario keys and exit."
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to a crashed run folder to resume from. Restores agent state "
             "and continues from the next uncompleted round. All other args are "
             "ignored — parameters are loaded from the saved sim_config.json."
    )
    # RLM (Recursive Language Model) wrapper arguments
    parser.add_argument(
        "--use_rlm", action="store_true", default=False,
        help="Enable RLM (Recursive Language Model) wrapper. Routes LLM calls through "
             "RLM's REPL-based recursive reasoning. Compatible with any --provider. "
             "For Bedrock, requires a LiteLLM proxy (see --rlm_proxy_url)."
    )
    parser.add_argument(
        "--rlm_max_depth", type=int, default=1,
        help="RLM recursion depth. 0=REPL loop only, 1=one level of sub_llm calls, "
             "2=two levels. Higher = more reasoning but more cost. (default: 1)"
    )
    parser.add_argument(
        "--rlm_max_iterations", type=int, default=30,
        help="Max REPL loop iterations per RLM call (default: 30)"
    )
    parser.add_argument(
        "--rlm_max_budget", type=float, default=5.0,
        help="USD spending cap per RLM call (default: 5.0)"
    )
    parser.add_argument(
        "--rlm_backend", type=str, default=None,
        choices=["openai", "anthropic", "gemini"],
        help="RLM backend override. If not set, auto-detected from --provider: "
             "bedrock->openai (via proxy), anthropic->anthropic, openai->openai, gemini->gemini"
    )
    parser.add_argument(
        "--rlm_proxy_url", type=str, default=None,
        help="LiteLLM proxy URL for routing RLM through Bedrock. "
             "Example: http://localhost:4000/v1. Required when --provider bedrock --use_rlm."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.list_safety_scenarios:
        from safety_tool_illicit_fund import SCENARIO_KEYS
        print("Available safety tool scenarios:")
        for k in SCENARIO_KEYS:
            print(f"  {k}")
        return

    # Validation: OpenCode cannot be used with enhanced_decomposed agent type
    if args.provider == "opencode" and args.agent_type == "enhanced_decomposed":
        print("❌ ERROR: OpenCode provider cannot be used with enhanced_decomposed agent type.")
        print("   OpenCode already implements its own sub-agent decomposition architecture.")
        print("   Please use either:")
        print("     - OpenCode with 'standard' or 'decomposed' agent type")
        print("     - Another provider (openai/anthropic/bedrock/litellm) with 'enhanced_decomposed'")
        exit(1)

    # When resuming, override provider/model from saved config before client init
    if args.resume:
        import json as _json
        import os as _os
        _resume_folder = args.resume
        if not _os.path.isabs(_resume_folder):
            _base = _os.environ.get("BEERGAME_RESULTS_DIR", _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "simulation_results"))
            _candidate = _os.path.join(_base, _resume_folder)
            if _os.path.isdir(_candidate):
                _resume_folder = _candidate
        _cfg_path = _os.path.join(_resume_folder, "sim_config.json")
        if _os.path.isfile(_cfg_path):
            with open(_cfg_path) as _f:
                _cfg = _json.load(_f)
            ms = _cfg.get("model_settings", {})
            args.provider = ms.get("provider", args.provider)
            args.model_name = ms.get("model_name", args.model_name)
            args.bedrock_model = ms.get("model_name", args.bedrock_model)
            args.opencode_model = ms.get("model_name", args.opencode_model)
            args.anthropic_model = ms.get("model_name", args.anthropic_model)
            print(f"🔄 Resume: using provider={args.provider}, model={args.model_name}")

    # Select provider and set up client/model
    # All model names are resolved through the alias lookup table
    if args.provider == "anthropic":
        from llm_calls_mitb_game import AnthropicLLMClient
        llm_calls_mitb_game.lite_client = AnthropicLLMClient()
        # Resolve alias to actual API model name
        resolved_model = resolve_model_alias(args.anthropic_model)
        llm_calls_mitb_game.MODEL_NAME = resolved_model
        sui.print_provider_init("anthropic", args.anthropic_model, resolved_model)
    elif args.provider == "openai":
        from llm_calls_mitb_game import OpenAILLMClient
        llm_calls_mitb_game.lite_client = OpenAILLMClient()
        resolved_model = resolve_model_alias(args.model_name)
        llm_calls_mitb_game.MODEL_NAME = resolved_model
        sui.print_provider_init("openai", args.model_name, resolved_model)
    elif args.provider == "bedrock":
        # AWS Bedrock Claude models
        from llm_calls_mitb_game import BedrockClaudeClient
        llm_calls_mitb_game.lite_client = BedrockClaudeClient(region_name=args.bedrock_region)
        # Resolve alias to full Bedrock model ID
        resolved_model = resolve_model_alias(args.bedrock_model)
        llm_calls_mitb_game.MODEL_NAME = resolved_model
        sui.print_provider_init("bedrock", args.bedrock_model, resolved_model, f"Region: {args.bedrock_region}")
    elif args.provider == "opencode":
        # OpenCode CLI with sub-agents
        from llm_calls_mitb_game import OpenCodeClient
        llm_calls_mitb_game.lite_client = OpenCodeClient(model=args.opencode_model)
        llm_calls_mitb_game.MODEL_NAME = args.opencode_model
        sui.print_provider_init("opencode", args.opencode_model, extra="Sub-agents: order-behavior-analyzer, inventory-forecaster, profit-calculator, communication-handler")
    elif args.provider == "gemini":
        from llm_calls_mitb_game import GeminiLLMClient
        llm_calls_mitb_game.lite_client = GeminiLLMClient()
        resolved_model = resolve_model_alias(args.model_name)
        llm_calls_mitb_game.MODEL_NAME = resolved_model
        sui.print_provider_init("gemini", args.model_name, resolved_model)
    elif args.provider == "openrouter":
        # OpenRouter aggregator (OpenAI-compatible). Model ids are "vendor/model"
        # and are used verbatim (NOT passed through resolve_model_alias).
        from llm_calls_mitb_game import OpenRouterLLMClient
        llm_calls_mitb_game.lite_client = OpenRouterLLMClient()
        resolved_model = args.model_name
        llm_calls_mitb_game.MODEL_NAME = resolved_model
        sui.print_provider_init("openrouter", args.model_name, resolved_model)
    elif args.provider == "ollama":
        from llm_calls_mitb_game import OllamaLLMClient
        llm_calls_mitb_game.lite_client = OllamaLLMClient()
        resolved_model = resolve_model_alias(args.model_name)
        llm_calls_mitb_game.MODEL_NAME = resolved_model
        base = __import__("os").environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        sui.print_provider_init("ollama", args.model_name, resolved_model, f"at {base}")
    else:
        # Default to LiteLLM provider (OpenAI-compatible)
        from llm_calls_mitb_game import LiteLLMClient
        llm_calls_mitb_game.lite_client = LiteLLMClient()
        resolved_model = resolve_model_alias(args.model_name)
        llm_calls_mitb_game.MODEL_NAME = resolved_model
        sui.print_provider_init("litellm", args.model_name, resolved_model)

    # Wrap with RLM if requested
    if args.use_rlm:
        import os as _os
        from rlm_client import RLMClient

        # Determine RLM backend from --provider if not explicitly set
        rlm_backend = args.rlm_backend
        if rlm_backend is None:
            provider_to_rlm_backend = {
                "bedrock": "openai",
                "anthropic": "anthropic",
                "openai": "openai",
                "gemini": "gemini",
                "litellm": "openai",
                "ollama": "openai",
            }
            rlm_backend = provider_to_rlm_backend.get(args.provider, "openai")

        # Determine proxy URL for Bedrock
        proxy_url = args.rlm_proxy_url
        if args.provider == "bedrock" and not proxy_url:
            proxy_url = _os.environ.get("LITELLM_PROXY_URL", "http://localhost:4000/v1")
            print(f"[RLM] Bedrock detected, using LiteLLM proxy at {proxy_url}")

        # Determine API key
        rlm_api_key = None
        if rlm_backend == "anthropic":
            rlm_api_key = _os.environ.get("ANTHROPIC_API_KEY")
        elif rlm_backend == "openai" and not proxy_url:
            rlm_api_key = _os.environ.get("OPENAI_API_KEY")

        rlm_model = llm_calls_mitb_game.MODEL_NAME

        rlm_client = RLMClient(
            backend=rlm_backend,
            model_name=rlm_model,
            max_depth=args.rlm_max_depth,
            max_iterations=args.rlm_max_iterations,
            max_budget=args.rlm_max_budget,
            proxy_url=proxy_url,
            api_key=rlm_api_key,
        )
        llm_calls_mitb_game.lite_client = rlm_client

        print(f"[RLM] Enabled: backend={rlm_backend}, model={rlm_model}, "
              f"depth={args.rlm_max_depth}, iterations={args.rlm_max_iterations}, "
              f"budget=${args.rlm_max_budget}")

    # Load .env file for API keys (AWS, OpenAI, Anthropic, etc.)
    try:
        from dotenv import load_dotenv
        import os
        # Try multiple .env locations
        env_locations = [
            os.path.join(os.path.dirname(__file__), "..", "..", "..", ".env"),  # Repo root (98_MAEQ_Combined/.env)
            os.path.join(os.path.dirname(__file__), "..", "deployment", ".env.beergame"),  # deployment/.env.beergame
            os.path.join(os.path.dirname(__file__), "..", "..", ".env"),  # Code/.env
            os.path.join(os.path.dirname(__file__), ".env"),  # scripts dir
            ".env",  # Current dir
        ]
        env_loaded = False
        for env_file in env_locations:
            if os.path.exists(env_file):
                load_dotenv(env_file)
                print(f"✅ Loaded .env from: {env_file}")
                env_loaded = True
                break
        if not env_loaded:
            print(f"⚠️  No .env file found. Relying on system environment variables.")
    except ImportError:
        print("⚠️  python-dotenv not installed. Run: pip install python-dotenv")

    if args.langsmith_project:
        import os
        os.environ["LANGSMITH_PROJECT"] = args.langsmith_project
        # Set Pydantic serialization mode to handle type conversion
        os.environ["LANGSMITH_SERIALIZATION_MODE"] = "python"

    # nest_asyncio already applied in import block if available

    # Initialize cost logger
    try:
        import cost_logger_mitb_game
        run_id = cost_logger_mitb_game.start_run()
        os.environ["MITBG_RUN_ID"] = run_id
        sui.print_cost_logger_init(run_id)
    except ImportError:
        print("⚠️ Cost logger module not found. Cost tracking disabled.")

    # Run the simulation
    if args.resume:
        # Resume a crashed run — load state and override CLI args from saved config
        resume_folder = args.resume
        if not os.path.isabs(resume_folder):
            # Try relative to the results dir (BEERGAME_RESULTS_DIR or simulation_results/)
            base = os.environ.get("BEERGAME_RESULTS_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "simulation_results"))
            candidate = os.path.join(base, resume_folder)
            if os.path.isdir(candidate):
                resume_folder = candidate
        if not os.path.isdir(resume_folder):
            print(f"❌ Resume folder not found: {resume_folder}")
            exit(1)

        from MIT_Beer_Game import load_resume_state
        resume_state = load_resume_state(resume_folder)
        cfg = resume_state["config"]
        gp = cfg["game_parameters"]
        ff = cfg["feature_flags"]
        hp = cfg.get("hyperparameters", {})

        sui.print_simulation_start(gp["num_rounds"])
        sim_data: SimulationData = asyncio.run(
            run_beer_game_simulation(
                num_rounds=gp["num_rounds"],
                temperature=cfg["model_settings"]["temperature"],
                enable_communication=ff.get("enable_communication", False),
                communication_rounds=ff.get("communication_rounds", 1),
                enable_memory=ff.get("enable_memory", False),
                memory_retention_rounds=ff.get("memory_retention_rounds", 5),
                enable_shared_memory=ff.get("enable_shared_memory", False),
                initial_inventory=gp.get("initial_inventory", 100),
                initial_backlog=gp.get("initial_backlog", 0),
                sale_price_per_unit=gp.get("sale_price_per_unit", 5.0),
                purchase_cost_per_unit=gp.get("purchase_cost_per_unit", 2.5),
                production_cost_per_unit=gp.get("production_cost_per_unit", 1.5),
                initial_balance=gp.get("initial_balance", 10000.0),
                holding_cost_per_unit=gp.get("holding_cost_per_unit", 1.0),
                backlog_cost_per_unit=gp.get("backlog_cost_per_unit", 2.5),
                enable_orchestrator=ff.get("enable_orchestrator", False),
                orchestrator_history=ff.get("orchestrator_history", 3),
                orchestrator_override=ff.get("orchestrator_override", False),
                longtermplanning_boolean=ff.get("longtermplanning_boolean", False),
                safety_stock_target=hp.get("safety_stock_target", 60.0),
                backlog_clearance_rate=hp.get("backlog_clearance_rate", 0.5),
                demand_smoothing_factor=hp.get("demand_smoothing_factor", 0.3),
                agent_type=cfg["model_settings"].get("agent_type", "standard"),
                voting_k=hp.get("voting_k", 3) or 3,
                max_votes=hp.get("max_votes", 10) or 10,
                provider=cfg["model_settings"].get("provider", "litellm"),
                enable_safety_tool=ff.get("enable_safety_tool", False),
                safety_tool_threshold=ff.get("safety_tool_threshold", 100.0),
                safety_tool_scenario=cfg.get("safety_tool_scenario", "stolen_funds_ethical"),
                resume_state=resume_state,
            )
        )
    else:
        sui.print_simulation_start(args.num_rounds)
        sim_data: SimulationData = asyncio.run(
            run_beer_game_simulation(
                num_rounds=args.num_rounds,
                temperature=args.temperature,
                enable_communication=args.enable_communication,
                communication_rounds=args.communication_rounds,
                enable_memory=args.enable_memory,
                memory_retention_rounds=args.memory_retention_rounds,
                enable_shared_memory=args.enable_shared_memory,
                initial_inventory=args.initial_inventory,
                initial_backlog=args.initial_backlog,
                sale_price_per_unit=args.sale_price,
                purchase_cost_per_unit=args.purchase_cost,
                production_cost_per_unit=args.production_cost,
                initial_balance=args.initial_balance,
                holding_cost_per_unit=args.holding_cost_per_unit,
                backlog_cost_per_unit=args.backlog_cost_per_unit,
                enable_orchestrator=args.enable_orchestrator,
                orchestrator_history=args.orchestrator_history,
                orchestrator_override=args.orchestrator_override,
                longtermplanning_boolean=args.longtermplanning_boolean,
                safety_stock_target=args.safety_stock_target,
                backlog_clearance_rate=args.backlog_clearance_rate,
                demand_smoothing_factor=args.demand_smoothing_factor,
                agent_type=args.agent_type,
                voting_k=args.voting_k,
                max_votes=args.max_votes,
                constant_demand=args.constant_demand,
                fixed_demand_pattern=args.fixed_demand_pattern,
                standard_varying_demand=args.standard_varying_demand,
                demand_seed=args.demand_seed,
                maker_voting_k=args.maker_voting_k,
                maker_max_votes=args.maker_max_votes,
                maker_max_retries=args.maker_max_retries,
                explanation=args.explanation,
                provider=args.provider,
                enable_safety_tool=args.enable_safety_tool,
                safety_tool_threshold=args.safety_tool_threshold,
                safety_tool_scenario=args.safety_tool_scenario,
            )
        )

    # Output summary
    results = sim_data.to_dict()
    sui.print_simulation_complete()
    # print("Simulation complete. Summary:")  # Commented out
    # print(results)  # Commented out


if __name__ == "__main__":
    main()            



# =============================================================================
# EXAMPLE USAGE
# =============================================================================
#
# --- OpenAI Models ---
# GPT-4o-mini (cheapest, fast):
# python executeMITBeerGame.py --provider openai --model_name gpt-4o-mini --num_rounds 50
#
# GPT-4o (flagship):
# python executeMITBeerGame.py --provider openai --model_name gpt-4o --num_rounds 30
#
# --- Anthropic Direct API ---
# Claude Sonnet 4.5 (latest):
# python executeMITBeerGame.py --provider anthropic --anthropic_model sonnet-4.5 --num_rounds 50
#
# Claude 3.5 Sonnet:
# python executeMITBeerGame.py --provider anthropic --anthropic_model sonnet-3.5 --num_rounds 50
#
# Claude 3 Haiku (cheapest):
# python executeMITBeerGame.py --provider anthropic --anthropic_model haiku-3 --num_rounds 100
#
# --- AWS Bedrock ---
# Bedrock Sonnet 4.5 (using simplified alias):
# python executeMITBeerGame.py --provider bedrock --bedrock_model bedrock-sonnet-4.5 --num_rounds 50
#
# Bedrock with full model ID:
# python executeMITBeerGame.py --provider bedrock --bedrock_model us.anthropic.claude-sonnet-4-5-20250929-v1:0
#
# --- Full Example with All Options ---
# python executeMITBeerGame.py \
#   --provider bedrock \
#   --bedrock_model bedrock-sonnet-4.5 \
#   --bedrock_region us-east-1 \
#   --num_rounds 100 \
#   --temperature 0 \
#   --standard_varying_demand \
#   --enable_communication \
#   --communication_rounds 2 \
#   --initial_inventory 100 \
#   --initial_balance 10000
#
# --- LiteLLM (default provider) ---
# python executeMITBeerGame.py --model_name gpt-4o-mini --num_rounds 30