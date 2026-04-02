# Design Document: Integrating Cosmos-Policy into RLinf for RL Training

**Author:** ningxu
**Date:** 2026-03-02
**Status:** Draft v2

---

## 1. Executive Summary

This document designs the integration of [Cosmos-Policy](https://github.com/nvidia-cosmos/cosmos-policy) (NVIDIA's unified video diffusion policy, 2B params) into the [RLinf](https://github.com/volcengine/RLinf) reinforcement learning framework. The goal is to enable RL fine-tuning of Cosmos-Policy using RLinf's distributed training infrastructure, leveraging its built-in world model as a neural simulator — analogous to how RLinf currently uses Wan 2.2 + OpenVLA-OFT.

**Key Insight**: Unlike the current Wan + OpenVLA setup (where world model and policy are separate), Cosmos-Policy is a **single unified model** that jointly predicts actions, future states, and values via latent video diffusion. It also uses **diffusion-based** action generation (not autoregressive tokens), fundamentally changing how log-probabilities work for policy gradient methods.

**Proposed Approach**: A two-phase integration:
- **Phase 1**: Use Cosmos-Policy's world model capability as a drop-in replacement for WanEnv (the neural simulator), while keeping an existing autoregressive VLA as the trainable policy. This validates the world model quality independently.
- **Phase 2**: Wrap the full Cosmos-Policy as a trainable diffusion RL policy using DPPO (Diffusion Policy Policy Optimization), with flow-matching loss as a log-probability proxy.

**Feasibility**: HIGH — RLinf already has a proven world model RL pipeline (Wan + OpenVLA-OFT), clean interfaces (`BasePolicy`, env factory), and Cosmos-Policy targets the same benchmarks (LIBERO). The 2B model is smaller than the 7B OpenVLA-OFT, so memory is not a blocker.

---

## 2. Architecture Comparison

### 2.1 Current RLinf Embodied RL Pipeline (Wan + OpenVLA-OFT)

```
┌────────────────────────┐         ┌──────────────────────────────┐
│  MultiStepRolloutWorker │         │  EnvWorker                    │
│  (OpenVLA-OFT 7B)       │         │  (WanEnv)                     │
│  - Autoregressive VLA   │         │  - Wan 2.2 DiT (frozen ~1.3B) │
│  - Token-level log-prob │         │  - Video diffusion simulator  │
│  - Discrete action toks │         │  - ResNet reward model        │
└────────────┬───────────┘         └──────────────┬────────────────┘
             │                                     │
             │◄── obs {main_img 256², states[16],  │
             │         task_descriptions}           │
             │── chunk_actions [B,8,7] ───────────►│
             │◄── chunk_rewards [B,8], dones ──────│
             │                                     │
┌────────────▼───────────┐
│  EmbodiedFSDPActor      │
│  - GRPO (token-level)   │
│  - PPO-clip loss        │
│  - Updates OpenVLA only │
└─────────────────────────┘

3 separate models: Policy (7B), World Model (~1.3B), Reward Model (ResNet)
Log-probs:  Natural token-level autoregressive probabilities
RL algo:    GRPO with token-level advantages, group_size=8
```

### 2.2 Cosmos-Policy Unified Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│              CosmosPolicyVideo2WorldModel (2B DiT)               │
│                                                                   │
│  Latent Sequence Layout (LIBERO, state_t=9):                     │
│  ┌───────┬────────┬───────┬─────────┬────────┬────────┬─────────┬──────────┬───────┐
│  │ blank │ proprio│ wrist │ primary │ ACTION │ fut.   │ fut.    │ fut.     │ VALUE │
│  │       │ (cond) │ (cond)│ (cond)  │ (gen)  │ proprio│ wrist   │ primary  │ (gen) │
│  │ idx=0 │ idx=1  │ idx=2 │ idx=3   │ idx=4  │ idx=5  │ idx=6   │ idx=7    │ idx=8 │
│  └───────┴────────┴───────┴─────────┴────────┴────────┴─────────┴──────────┴───────┘
│     conditioning (frozen/injected)   ◄── denoised jointly by DiT ──────────────►   │
│                                                                                      │
│  Model outputs (simultaneously):                                                     │
│  - Actions:       extracted from latent idx=4  → [chunk=16, action_dim=7]           │
│  - Future states: decoded from latents idx=5-7 → images + proprio                   │
│  - Value:         extracted from latent idx=8  → scalar ∈ [0,1]                     │
│                                                                                      │
│  Key properties:                                                                     │
│  - Diffusion-based (flow matching / EDM), NOT autoregressive                        │
│  - 5 denoising steps for action, 1 for future state/value                           │
│  - Image resolution: 224×224                                                         │
│  - VAE: Wan2.1 (temporal=4x, spatial=8x compression → 16ch, 28×28 latents)         │
│  - Text conditioning: T5 embeddings [512, 1024], pre-cached as .pkl                │
│  - Noise schedule: HybridEDMSDE (70% log-normal + 30% uniform)                     │
└──────────────────────────────────────────────────────────────────┘
```

### 2.3 Key Differences

| Aspect | Wan + OpenVLA-OFT (current) | Cosmos-Policy (target) |
|--------|---------------------------|----------------------|
| Policy type | Autoregressive VLM (7B) | Diffusion DiT (2B) |
| World model | Separate Wan 2.2 DiT | Built into same model |
| Value function | None (GRPO, no baseline) | Built into latent seq |
| Action generation | Token sampling | Latent denoising + extraction |
| Log-prob | Per-token CE (natural) | Flow-matching loss (proxy) |
| Chunk size | 8 | 16 |
| Image resolution | 256×256 | 224×224 |
| Wrist camera | Not used | Used (2nd camera) |
| Proprioception | Dummy zeros [B,16] | Real proprio [B,9] |
| Reward model | ResNet on generated frames | Built-in value OR external ResNet |

---

## 3. Integration Strategy

### 3.1 Phase 1: Cosmos World Model as Neural Simulator

Use Cosmos-Policy's **world model mode** (condition on action, predict future state) as a drop-in replacement for WanEnv. Keep the existing OpenVLA-OFT as the trainable policy.

```
OpenVLA-OFT (trainable, unchanged)
         │
         ▼
CosmosWorldModelEnv (frozen, NEW)   ←── replaces WanEnv
  - CosmosPolicyVideo2WorldModel in world-model mode
  - Condition on current obs + action → predict future state
  - ResNet reward model scores future frames
```

**Value**: Validates world model quality, env interface, and data pipeline independently of the diffusion RL challenge.

### 3.2 Phase 2: Full Diffusion RL with DPPO

Wrap Cosmos-Policy as a trainable diffusion RL policy using DPPO.

```
CosmosRLPolicy (trainable, NEW)
  - predict_action_batch(): diffusion denoising → actions
  - default_forward(): flow-matching log-prob for PPO
  - Built-in value head from latent idx=8
         │
         ▼
Environment options:
  A) CosmosWorldModelEnv (frozen copy, neural sim)
  B) LIBERO simulator (ground-truth)
  C) Both (world model for training, simulator for eval)
```

### 3.3 Log-Probability for Diffusion Policies

The core RL challenge: GRPO/PPO requires `log π(a|s)`, which diffusion models don't naturally provide.

**Recommended approach: DPPO** (Diffusion Policy Policy Optimization, [Ren et al. 2025](https://arxiv.org/abs/2409.00588)):

For flow matching, the log-probability proxy is the negative flow-matching loss:

```
log π(a|s) ∝ -E_t[ ||v_θ(a_t, t, s) - (a - ε)||² ]
```

where `a_t = (1-t)·a + t·ε` is the noised action at timestep t, `v_θ` is the velocity prediction, and the expectation is over random timesteps.

This gives a differentiable log-prob estimate that plugs into PPO-clip:
```
L_PPO = -E[ min(r(θ)·A, clip(r(θ), 1-ε, 1+ε)·A) ]
where r(θ) = exp(log π_new(a|s) - log π_old(a|s))
```

**Fallback**: Reward-weighted regression (RWR) — directly weight the denoising loss by advantage, no log-prob needed. Simpler but less sample-efficient.

---

## 4. Detailed Design

### 4.1 Phase 1: CosmosWorldModelEnv

#### 4.1.1 Class Design

**File**: `rlinf/envs/world_model/world_model_cosmos_env.py`

```python
class CosmosWorldModelEnv:
    """
    World model environment using Cosmos-Policy's video prediction capability.
    Drop-in replacement for WanEnv.

    The Cosmos model runs in "world model mode": given current state s and action a,
    it predicts future state s' by conditioning on (s, a) and denoising only the
    future state latent frames.
    """

    def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info=None):
        # Load CosmosPolicyVideo2WorldModel (frozen)
        self.model = load_cosmos_model(cfg.cosmos_wm.ckpt_path, cfg.cosmos_wm.config_name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        # Load Wan2.1 VAE tokenizer
        self.tokenizer = load_wan_vae(cfg.cosmos_wm.vae_path)

        # Load reward model
        self.reward_model = load_reward_model(cfg.reward_model)

        # Load LIBERO demo dataset for initial states
        self.dataset = load_libero_init_dataset(cfg)

        # T5 text embeddings (pre-cached)
        self.t5_cache = load_t5_cache(cfg.cosmos_wm.t5_cache_path)

        # Action normalization stats
        self.dataset_stats = load_dataset_stats(cfg.cosmos_wm.dataset_stats_path)

    def reset(self, seed=None, episode_indices=None):
        """Sample initial states from LIBERO demo dataset."""
        # Load initial frame, proprio, task description for each env
        # Return obs dict compatible with RLinf format
        return obs_dict, infos

    def chunk_step(self, policy_output_action):
        """
        Execute one chunk step using cosmos world model.

        Args:
            policy_output_action: [num_envs, chunk_size, action_dim]

        Returns:
            obs_list, chunk_rewards, chunk_terminations, chunk_truncations, infos
        """
        # 1. Normalize actions using cosmos dataset_stats
        normalized_actions = normalize_actions(policy_output_action, self.dataset_stats)

        # 2. Build cosmos data_batch from current observation
        data_batch = self._build_world_model_batch(normalized_actions)

        # 3. Run cosmos world model (condition on obs+action, denoise future state)
        generated_latent = self.model.generate_samples_from_batch(
            data_batch, num_steps=self.cfg.num_denoising_steps,  # typically 1
            seed=self._rng_seed,
        )

        # 4. Decode future images from latent
        future_images = self._decode_future_images(generated_latent)

        # 5. Update current observation
        self.current_obs = future_images

        # 6. Score with reward model
        chunk_rewards = self._compute_rewards(future_images)

        # 7. Compute terminations/truncations
        ...

        return [extracted_obs], chunk_rewards, chunk_terminations, chunk_truncations, [infos]

    def _build_world_model_batch(self, normalized_actions):
        """
        Construct the cosmos latent sequence for world model inference.

        In world model mode, we condition on:
          - Current state (proprio, wrist img, primary img) at indices 1-3
          - Action chunk at index 4 (injected into latent)
        And denoise:
          - Future state (proprio, wrist img, primary img) at indices 5-7
          - Value at index 8
        """
        # Encode current images with VAE
        image_sequence = self._build_image_sequence()  # [B, 3, T_raw, 224, 224]

        # VAE encode → latent [B, 16, state_t, 28, 28]
        latents = self.tokenizer.encode(image_sequence)

        # Inject proprio into latent at proprio_idx
        latents = replace_latent_with_proprio(latents, self.current_proprio, proprio_idx=1)

        # Inject action into latent at action_idx
        latents = replace_latent_with_action_chunk(
            latents, normalized_actions, action_idx=4,
            chunk_size=self.chunk_size, action_dim=self.action_dim
        )

        # Build full data_batch dict
        data_batch = {
            "video": image_sequence,
            "t5_text_embeddings": self.t5_cache[self.current_task_ids],
            "fps": torch.full((self.num_envs,), 16),
            "num_conditional_frames": self.model.config.min_num_conditional_frames,
            "proprio": self.current_proprio,
            # latent index tensors...
        }
        return data_batch
```

#### 4.1.2 Observation Format Bridging

The policy (OpenVLA-OFT) expects 256×256 images with no wrist camera. Cosmos generates 224×224 with wrist camera. Bridging options:

| Strategy | Description |
|----------|-------------|
| **Resize at env boundary** (recommended) | CosmosWorldModelEnv outputs 256×256 by upscaling cosmos 224→256. Simple, compatible with existing policy. |
| **Native 224×224** | Change policy input to 224×224. Requires retraining or fine-tuning the policy. |
| **Multi-resolution** | Generate at 224, resize to 256 for reward model if needed. |

For Phase 1, we resize cosmos output to 256×256 at the env boundary to maintain compatibility with existing policies.

#### 4.1.3 Action Format Bridging

| Aspect | OpenVLA-OFT output | Cosmos world model input |
|--------|-------------------|------------------------|
| Chunk size | 8 | 16 (configurable) |
| Action dim | 7 | 7 |
| Normalization | Raw | Normalized to [-1, 1] |
| Gripper | [0,1] → {-1,+1} | [-1, 1] continuous |

**Solution**: Add cosmos-specific action preparation in `rlinf/envs/action_utils.py`:

```python
def prepare_actions_for_cosmos(chunk_actions, dataset_stats):
    """Normalize raw policy actions to cosmos [-1,1] format."""
    return normalize_actions(chunk_actions, dataset_stats)
```

For chunk size mismatch (policy=8, cosmos=16), two options:
- **(a)** Configure the policy to output 16-step chunks (preferred if using cosmos-specific policy)
- **(b)** Pad/repeat actions to fill 16 steps (hacky but works for Phase 1 testing)

#### 4.1.4 Reward Computation

Two reward sources available:

1. **External ResNet reward model** (same as WanEnv): Score generated future images. May need to handle 224→256 resize or retrain for 224×224 input.

2. **Cosmos built-in value prediction**: Extract value from latent idx=8 of the generated sequence. This is a task completion probability ∈ [0,1], similar to the ResNet reward model output.

**Recommendation**: Use external ResNet reward model for Phase 1 (apples-to-apples comparison with WanEnv). Explore cosmos value as reward signal in Phase 2.

#### 4.1.5 Registration

```python
# rlinf/envs/__init__.py
class SupportedEnvType(Enum):
    ...
    COSMOSWM = "cosmos_wm"

def get_env_cls(env_type, env_cfg=None):
    ...
    elif env_type == SupportedEnvType.COSMOSWM:
        from rlinf.envs.world_model.world_model_cosmos_env import CosmosWorldModelEnv
        return CosmosWorldModelEnv
```

---

### 4.2 Phase 2: CosmosRLPolicy

#### 4.2.1 Policy Wrapper

**File**: `rlinf/models/embodiment/cosmos_policy/cosmos_rl_policy.py`

```python
class CosmosRLPolicy(BasePolicy, nn.Module):
    """
    Wraps CosmosPolicyVideo2WorldModel for RL training via DPPO.

    Key insight: for flow matching, the log-prob proxy is:
      log π(a|s) ∝ -E_t[ ||v_θ(a_t, t, s) - (a - ε)||² ]
    This is differentiable and compatible with PPO-clip.
    """

    def __init__(self, config):
        super().__init__()
        self.model = load_cosmos_model(config)          # CosmosPolicyVideo2WorldModel
        self.tokenizer = load_wan_vae(config.vae_path)  # Frozen
        self.dataset_stats = load_dataset_stats(config)

        self.chunk_size = config.chunk_size      # 16
        self.action_dim = config.action_dim      # 7
        self.num_denoising_steps = config.num_denoising_steps  # 5

        # Freeze VAE (always frozen)
        for p in self.tokenizer.parameters():
            p.requires_grad = False

    def predict_action_batch(self, env_obs, **kwargs):
        """
        Rollout inference: run diffusion denoising to generate actions.

        Returns:
            actions: [B, chunk_size, action_dim] numpy
            result: dict with prev_logprobs, prev_values, forward_inputs
        """
        # 1. Preprocess observations → cosmos data_batch
        data_batch = self._obs_to_data_batch(env_obs)

        # 2. Run denoising (policy mode: denoise action + future + value jointly)
        generated_latent, denoising_trajectory = self.model.generate_samples_from_batch(
            data_batch,
            num_steps=self.num_denoising_steps,
            return_trajectory=True,  # Store intermediate states for log-prob
        )

        # 3. Extract actions from latent
        normalized_actions = extract_action_chunk_from_latent_sequence(
            generated_latent,
            action_shape=(self.chunk_size, self.action_dim),
            action_indices=data_batch["action_latent_idx"],
        )
        actions = unnormalize_actions(normalized_actions, self.dataset_stats)

        # 4. Compute log-prob proxy (flow-matching loss)
        prev_logprobs = self._compute_logprob(data_batch, normalized_actions)

        # 5. Extract value from latent
        prev_values = self._extract_value(generated_latent, data_batch["value_latent_idx"])

        result = {
            "prev_logprobs": prev_logprobs,     # [B, 1] or [B, chunk_size]
            "prev_values": prev_values,          # [B, 1]
            "forward_inputs": {
                "data_batch": data_batch,        # Conditioning info for training replay
                "normalized_actions": normalized_actions.detach(),  # Clean actions
            },
        }
        return actions.cpu().numpy(), result

    def default_forward(self, forward_inputs, compute_logprobs=True,
                        compute_entropy=False, compute_values=True, **kwargs):
        """
        Training forward: recompute log-prob and value for PPO update.

        Log-prob via flow matching:
          1. Sample random noise ε and timestep t ~ U(0,1)
          2. Compute noised action: a_t = (1-t)·a + t·ε
          3. Inject a_t into latent sequence
          4. Run model to predict velocity v_θ(a_t, t, s)
          5. log_prob = -||v_θ - (a - ε)||²
        """
        output = {}
        data_batch = forward_inputs["data_batch"]
        clean_actions = forward_inputs["normalized_actions"]  # [B, chunk, action_dim]

        if compute_logprobs:
            output["logprobs"] = self._compute_logprob(data_batch, clean_actions)

        if compute_entropy:
            # Approximate entropy for diffusion is challenging
            # Use negative expected log-prob as proxy
            output["entropy"] = self._estimate_entropy(data_batch, clean_actions)

        if compute_values:
            # Quick value estimation (1 denoising step with action conditioning)
            output["values"] = self._compute_value(data_batch, clean_actions)

        return output

    def _compute_logprob(self, data_batch, clean_actions):
        """
        Flow-matching log-prob proxy.

        For each sample in the batch:
          1. Sample noise ε ~ N(0, I) and timestep t ~ U(0, 1)
          2. Compute a_t = (1-t)·a + t·ε
          3. Target velocity = a - ε
          4. Predicted velocity = v_θ(a_t, t, s)
          5. log_prob = -0.5 * ||v_pred - v_target||²

        Average over K random (ε, t) pairs for variance reduction.
        """
        B = clean_actions.shape[0]
        K = 4  # number of random samples for variance reduction

        total_logprob = torch.zeros(B, device=clean_actions.device)

        for _ in range(K):
            noise = torch.randn_like(clean_actions)
            t = torch.rand(B, 1, 1, device=clean_actions.device)

            noised_actions = (1 - t) * clean_actions + t * noise
            target_velocity = clean_actions - noise

            # Inject noised action into latent and run model
            predicted_velocity = self._predict_velocity(data_batch, noised_actions, t.squeeze())

            # Flow-matching log-prob
            step_logprob = -0.5 * ((predicted_velocity - target_velocity) ** 2).sum(dim=(-1, -2))
            total_logprob += step_logprob

        return (total_logprob / K).unsqueeze(-1)  # [B, 1]

    def _extract_value(self, generated_latent, value_latent_idx):
        """Extract value prediction from generated latent sequence."""
        # Value is encoded in the latent at value_latent_idx
        # Average the latent values to get a scalar
        value_latent = generated_latent[:, :, value_latent_idx]  # [B, 16, 28, 28]
        value = value_latent.mean(dim=(1, 2, 3))  # [B]
        # Map to [0, 1] via sigmoid
        return torch.sigmoid(value).unsqueeze(-1)  # [B, 1]
```

#### 4.2.2 DPPO Algorithm

**File**: `rlinf/algorithms/dppo.py`

```python
@register_advantage("dppo")
def compute_dppo_advantages(rewards, values, dones, gamma=0.99, lam=0.95, **kwargs):
    """
    GAE advantages for diffusion policy RL.

    Unlike GRPO (group-based, no value baseline), DPPO uses GAE with
    the cosmos value head as baseline.

    rewards: [T, B] (chunk-level rewards, summed over steps in chunk)
    values:  [T+1, B] (from cosmos value head)
    """
    return compute_gae(rewards, values, dones, gamma, lam)


class DPPOLoss:
    """PPO-clip loss for diffusion policies using flow-matching log-prob proxy."""

    def __call__(self, new_logprobs, old_logprobs, advantages,
                 clip_ratio=0.2, value_loss_coef=0.5,
                 new_values=None, returns=None):
        # Policy loss (PPO-clip)
        ratio = torch.exp(new_logprobs - old_logprobs)
        clipped = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio)
        policy_loss = -torch.min(ratio * advantages, clipped * advantages).mean()

        # Value loss (MSE)
        value_loss = 0.0
        if new_values is not None and returns is not None:
            value_loss = F.mse_loss(new_values, returns)

        return policy_loss + value_loss_coef * value_loss
```

#### 4.2.3 Model Registration

```python
# rlinf/models/__init__.py
class SupportedModel(Enum):
    ...
    COSMOS_POLICY = ("cosmos_policy", "embodied")

def get_model(model_cfg, torch_dtype=None):
    ...
    elif model_type == SupportedModel.COSMOS_POLICY:
        from rlinf.models.embodiment.cosmos_policy import get_model
        return get_model(model_cfg, torch_dtype)
```

#### 4.2.4 FSDP Strategy

```python
def wrap_cosmos_with_fsdp(model, fsdp_config):
    """
    FSDP wrapping strategy for Cosmos-Policy:
    - DiT blocks: FSDP sharded (trainable, 32 transformer blocks)
    - VAE: NOT wrapped (frozen, inference only)
    - Text encoder: NOT needed (T5 embeddings pre-cached)
    """
    # Freeze VAE
    for p in model.tokenizer.parameters():
        p.requires_grad = False

    # FSDP wrap DiT blocks (each block is ~60M params)
    from torch.distributed.fsdp.wrap import ModuleWrapPolicy
    policy = ModuleWrapPolicy({WanTransformerBlock})
    model.dit = FSDP(model.dit, auto_wrap_policy=policy,
                     mixed_precision=MixedPrecision(param_dtype=torch.bfloat16))

    return model
```

**Memory estimate (bf16)**:
| Component | Memory | Notes |
|-----------|--------|-------|
| DiT (2B params) | 4 GB | Frozen on env worker, FSDP-sharded on actor |
| VAE encoder/decoder | 0.5 GB | Frozen everywhere |
| Optimizer states (AdamW) | 16 GB | FSDP-sharded across GPUs |
| Activations + gradients | ~8 GB | With gradient checkpointing |
| **Actor worker total** | **~28 GB** | Per GPU with 4-GPU FSDP |
| **Env worker total** | **~5 GB** | Single GPU, inference only |
| **Rollout worker total** | **~5 GB** | Single GPU, inference only |

---

### 4.3 Rollout Architecture

#### Phase 1 Rollout Flow

```
┌──────────────────────────┐         ┌────────────────────────────────┐
│  MultiStepRolloutWorker   │         │  EnvWorker                      │
│  (OpenVLA-OFT 7B)         │         │  (CosmosWorldModelEnv)           │
│                           │         │                                  │
│  predict_action_batch()   │         │  Models (all frozen):            │
│  → tokens [B,8,7]        │         │  - CosmosPolicyVideo2WorldModel  │
│                           │         │  - WanVAE tokenizer              │
│                           │         │  - ResNet reward model           │
└──────────┬───────────────┘         └──────────────┬─────────────────┘
           │                                         │
           │◄── obs {main_img=224²→256²,             │
           │     states=proprio[9]→padded[16],       │
           │     task_descriptions}                   │
           │                                         │
           │── actions [B,8,7] ────────────────────►│
           │   (normalize, pad to 16 if needed)      │
           │                                         │
           │   CosmosWorldModelEnv.chunk_step():      │
           │   1. Normalize actions via dataset_stats │
           │   2. VAE encode current obs             │
           │   3. Inject action+proprio into latent  │
           │   4. Diffusion denoise (1 step)         │
           │   5. VAE decode future images           │
           │   6. ResNet reward model score          │
           │   7. Resize 224→256 for obs output      │
           │                                         │
           │◄── rewards [B,8], dones ────────────────│
```

#### Phase 2 Rollout Flow

```
┌──────────────────────────┐         ┌────────────────────────────────┐
│  MultiStepRolloutWorker   │         │  EnvWorker                      │
│  (CosmosRLPolicy 2B)      │         │  Options:                       │
│                           │         │  A) CosmosWorldModelEnv (frozen) │
│  predict_action_batch():  │         │  B) LIBERO sim (ground-truth)   │
│  1. VAE encode obs        │         │                                  │
│  2. Build latent seq      │         │                                  │
│  3. Diffusion denoise     │         │                                  │
│     (5 steps)             │         │                                  │
│  4. Extract actions       │         │                                  │
│  5. Flow-matching logprob │         │                                  │
│  6. Extract value         │         │                                  │
└──────────┬───────────────┘         └──────────────┬─────────────────┘
           │                                         │
           │◄── obs ────────────────────────────────│
           │── actions [B,16,7] ───────────────────►│
           │◄── rewards, dones ────────────────────│
           │                                         │
┌──────────▼───────────────┐
│  EmbodiedFSDPActor        │
│  - DPPO loss              │
│  - Flow-matching logprob  │
│  - Value loss             │
│  - FSDP across 4-8 GPUs  │
│  - Updates DiT only       │
└───────────────────────────┘
```

---

## 5. Key Technical Challenges and Mitigations

### 5.1 Diffusion Log-Prob for Policy Gradients

| Approach | Description | Pros | Cons |
|----------|-------------|------|------|
| **DPPO (recommended)** | Flow-matching loss as log-prob proxy | Theoretically grounded, PPO-compatible | Requires K forward passes per log-prob |
| **RWR (fallback)** | Weight denoising loss by advantage | Simple, no log-prob needed | Less sample-efficient |
| **REINFORCE** | Score function estimator | Simple gradient | High variance |
| **Score-based exact** | Integrate score over full trajectory | Exact under continuous limit | Very expensive |

**Plan**: Implement RWR first (simpler, for validation), then upgrade to DPPO.

### 5.2 Cosmos Data Batch Construction

**Challenge**: Building the cosmos `data_batch` dict requires careful latent sequence construction with specific index arithmetic (blank frame, proprio injection, action injection, etc.).

**Mitigation**: Wrap cosmos-policy's existing `get_action()` utility functions. Key functions to reuse:
- `prepare_images_for_model()` — image preprocessing
- `replace_latent_with_action_chunk()` — action injection
- `replace_latent_with_proprio()` — proprio injection
- `extract_action_chunk_from_latent_sequence()` — action extraction
- `normalize_actions()` / `unnormalize_actions()` — action normalization

### 5.3 Denoising Trajectory Storage

**Challenge**: For DPPO, we need to store the denoising trajectory (intermediate noised states) during rollout for later log-prob recomputation during training.

**Solution**: Don't store the trajectory. Instead, during training, **recompute** the log-prob from scratch using the clean action and fresh random noise. This is the standard DPPO approach — it's stochastic but unbiased.

### 5.4 Cosmos World Model Quality

**Challenge**: The cosmos world model predicts ONE future state per chunk (not per step). This means we get chunk-level rewards, not step-level.

**Mitigation options**:
- **(a)** Use chunk-level rewards directly (simpler, compatible with DPPO)
- **(b)** Interpolate between current and future state for step-level rewards (approximate)
- **(c)** Run cosmos multiple times for shorter chunks (expensive but more accurate)

**Recommendation**: Start with (a) chunk-level rewards.

### 5.5 Dependency Management

**Challenge**: cosmos-policy depends on `megatron-core`, `transformer-engine`, specific torch versions. RLinf has its own dependency tree.

**Mitigation**:
- Install cosmos-policy as a pip package (`pip install -e cosmos-policy/`)
- Resolve conflicts in a shared conda environment
- If conflicts are severe, **vendor** the minimal necessary cosmos-policy code into RLinf (model loading, latent utilities, action extraction)

---

## 6. Configuration

### 6.1 Phase 1 Config: Cosmos World Model + OpenVLA-OFT

**File**: `examples/embodiment/config/cosmos_libero_spatial_grpo_openvlaoft.yaml`

```yaml
# Same as wan_libero_spatial_grpo_openvlaoft.yaml, but swapping the env
defaults:
  - env/cosmos_libero_spatial@env.train
  - env/libero_spatial@env.eval    # eval on real simulator
  - ...existing model/actor configs...

algorithm:
  adv_type: grpo
  group_size: 8
  # ... same as wan config ...
```

**File**: `examples/embodiment/config/env/cosmos_libero_spatial.yaml`

```yaml
env_type: cosmos_wm
task_suite_name: libero_spatial
wm_env_type: libero

total_num_envs: null
auto_reset: False
max_steps_per_rollout_epoch: 240
max_episode_steps: 240

use_rel_reward: True
reward_coef: 1.0

chunk: 16                          # cosmos chunk size
image_size: [224, 224]             # cosmos native resolution
output_image_size: [256, 256]      # resize for compatibility with existing policy

cosmos_wm:
  ckpt_path: "path/to/cosmos-policy-libero-spatial-checkpoint"
  config_name: "cosmos_predict2_2b_480p_libero"
  vae_path: "path/to/Wan2.1_VAE.pth"
  t5_cache_path: "path/to/t5_embeddings/"
  dataset_stats_path: "path/to/dataset_stats.json"
  num_denoising_steps: 1          # world model uses 1 step
  use_proprio: true
  proprio_dim: 9

reward_model:
  type: TaskEmbedResnetRewModel
  from_pretrained: "path/to/resnet_rm.pth"

enable_offload: True
```

### 6.2 Phase 2 Config: Cosmos-Policy DPPO

**File**: `examples/embodiment/config/cosmos_libero_spatial_dppo.yaml`

```yaml
defaults:
  - env/cosmos_libero_spatial@env.train   # or libero_spatial for sim
  - env/libero_spatial@env.eval

algorithm:
  adv_type: dppo                  # NEW: diffusion PPO
  loss_type: dppo_actor           # NEW: flow-matching log-prob loss
  group_size: 1                   # no grouping (use value baseline instead)
  rollout_epoch: 16
  reward_type: chunk_level        # chunk-level rewards
  logprob_type: chunk_level       # chunk-level log-probs

  clip_ratio: 0.2
  value_loss_coef: 0.5
  gamma: 0.99
  gae_lambda: 0.95
  normalize_advantages: True

  dppo:
    num_logprob_samples: 4        # K random samples for log-prob estimation
    use_rwr_warmup: True          # start with RWR, switch to PPO
    rwr_warmup_steps: 100

actor:
  model:
    model_type: cosmos_policy
    ckpt_path: "path/to/cosmos-policy-sft-checkpoint"
    vae_path: "path/to/Wan2.1_VAE.pth"
    t5_cache_path: "path/to/t5_embeddings/"
    dataset_stats_path: "path/to/dataset_stats.json"

    chunk_size: 16
    action_dim: 7
    proprio_dim: 9
    state_t: 9
    num_denoising_steps: 5        # inference denoising steps
    image_resolution: 224

    precision: bfloat16
    gradient_checkpointing: True

  optim:
    lr: 1.0e-5                    # conservative for diffusion RL
    weight_decay: 0.01
    clip_grad: 1.0

  fsdp_config:
    wrap_policy: "transformer_block"  # wrap each DiT block
    mixed_precision: bfloat16
    activation_checkpointing: True
```

---

## 7. Task Breakdown and Implementation Plan

### Phase 0: Prerequisites (1 week)

| # | Task | Description | Effort |
|---|------|-------------|--------|
| 0.1 | Dependency resolution | Resolve version conflicts between RLinf and cosmos-policy. Create unified conda env. Test that both repos can be imported. | 2d |
| 0.2 | Checkpoint preparation | Download Cosmos-Policy LIBERO-spatial SFT checkpoint. Verify inference reproduces paper results. | 1d |
| 0.3 | T5 embedding cache | Pre-compute and cache T5 embeddings for all LIBERO tasks using cosmos-policy's `get_t5_embeddings.py`. | 0.5d |
| 0.4 | Reward model validation | Test ResNet reward model with 224×224 input (may need resize layer or retraining). | 1d |
| 0.5 | Cosmos-policy code study | Deep-dive into `get_action()`, `generate_samples_from_batch()`, latent injection functions. Write unit tests for key utilities. | 1.5d |

### Phase 1: Cosmos World Model Environment (2-3 weeks)

| # | Task | Description | Effort |
|---|------|-------------|--------|
| 1.1 | `CosmosWorldModelEnv` skeleton | Constructor, `reset()`, `chunk_step()`, `offload()`/`onload()`, `get_state()`/`set_state()`. Mirror WanEnv structure. | 3d |
| 1.2 | Cosmos model loading | Load `CosmosPolicyVideo2WorldModel` from checkpoint. Initialize VAE, load T5 cache, load dataset_stats. | 2d |
| 1.3 | LIBERO init state dataset | Load LIBERO demo data for initial observations (first frame + proprio + task description). Reuse cosmos-policy's `LIBERODataset` or write minimal loader. | 1.5d |
| 1.4 | `_build_world_model_batch()` | Construct cosmos data_batch from current obs + actions. Handle image preprocessing, VAE encoding, latent injection (action + proprio). | 3d |
| 1.5 | Future frame generation | Call `model.generate_samples_from_batch()` in world-model mode. VAE decode output latents to pixel images. | 2d |
| 1.6 | Reward computation | Score generated frames with ResNet reward model. Handle image resize if needed. Implement `_calc_step_reward()` and `_estimate_success_from_rewards()`. | 1.5d |
| 1.7 | Observation output | Format output obs dict: resize 224→256, handle wrist image (pass through or drop), proprio → states field. | 1d |
| 1.8 | Action preparation | Add `cosmos_wm` case to `prepare_actions()` in `action_utils.py`. Handle normalization, gripper format, chunk size. | 1d |
| 1.9 | Env registration | Add `COSMOSWM` to `SupportedEnvType` and `get_env_cls()`. | 0.5d |
| 1.10 | Config files | Create env YAML and training YAML for cosmos world model + OpenVLA-OFT. | 1d |
| 1.11 | Standalone env test | Test reset → chunk_step loop in isolation (no RL). Verify frame quality, reward values, memory usage. | 2d |
| 1.12 | End-to-end integration test | Full pipeline: cosmos env + OpenVLA-OFT rollout + GRPO training. Verify one training iteration completes. | 2d |
| 1.13 | World model quality eval | Compare cosmos WM vs Wan WM: FID of generated frames, reward distribution, rollout length. | 2d |

### Phase 2: CosmosRLPolicy + DPPO (3-4 weeks)

| # | Task | Description | Effort |
|---|------|-------------|--------|
| 2.1 | `CosmosRLPolicy` skeleton | `BasePolicy` subclass with `__init__`, model loading, tokenizer setup. | 2d |
| 2.2 | `predict_action_batch()` | Implement rollout inference: obs preprocessing → data_batch → denoising → action extraction → value extraction. | 3d |
| 2.3 | `_compute_logprob()` | Flow-matching log-prob proxy with K random (noise, timestep) samples. Inject noised action into latent, run model velocity prediction, compute MSE. | 4d |
| 2.4 | `default_forward()` | Training forward: recompute log-prob from saved clean actions. Compute value. Return logprobs, entropy, values. | 3d |
| 2.5 | `_obs_to_data_batch()` | Convert RLinf env obs dict to cosmos data_batch format. Handle image preprocessing, VAE encoding, T5 embedding lookup. | 2d |
| 2.6 | DPPO advantage function | Implement `compute_dppo_advantages()` with GAE using cosmos value head. Register in advantage registry. | 1.5d |
| 2.7 | DPPO loss function | PPO-clip loss + value loss using flow-matching log-prob. | 1.5d |
| 2.8 | RWR loss (fallback) | Reward-weighted regression: `loss = -advantage * denoising_loss`. Simpler, for initial validation. | 1d |
| 2.9 | Model registration | Add `COSMOS_POLICY` to `SupportedModel`. Implement `get_model()` factory. | 1d |
| 2.10 | FSDP wrapping | FSDP wrap DiT blocks, freeze VAE. Handle mixed precision, gradient checkpointing. | 2d |
| 2.11 | Weight sync | Implement `get_model_state_dict()` / `load_model_state_dict()` for actor↔rollout sync. Only sync DiT weights (not VAE). | 1.5d |
| 2.12 | `EmbodiedFSDPActor` adaptation | Add cosmos_policy branch to actor worker for custom loss computation, forward_inputs handling. | 2d |
| 2.13 | Config files | Create DPPO training config YAML. | 1d |
| 2.14 | Unit tests | Test log-prob computation, action extraction, value extraction, loss computation. | 2d |
| 2.15 | End-to-end training | Full DPPO training loop on LIBERO-spatial. Debug and tune. | 3d |
| 2.16 | LIBERO evaluation | Evaluate RL-trained cosmos policy on LIBERO simulator. Compare to SFT baseline (98.5%). | 2d |

### Phase 3: Optimization and Extensions (2+ weeks)

| # | Task | Description | Effort |
|---|------|-------------|--------|
| 3.1 | Throughput optimization | Profile bottlenecks. Optimize: VAE latent caching, batch inference, fewer denoising steps, torch.compile for DiT. | 3d |
| 3.2 | Memory optimization | Gradient checkpointing tuning, activation offloading, LoRA fine-tuning option. | 2d |
| 3.3 | Best-of-N planning | Implement test-time planning using cosmos value head: sample N action candidates, predict future + value for each, select best. | 3d |
| 3.4 | Multi-task LIBERO | Extend to all LIBERO suites: spatial, object, goal, long, 100. Handle per-suite T5 embeddings and dataset_stats. | 2d |
| 3.5 | RoboCasa / ALOHA | Extend to other platforms: adjust state_t (11 for RoboCasa/ALOHA), camera count, action/proprio dimensions. | 3d |
| 3.6 | Documentation | User guide, config reference, architecture diagram, example scripts. | 2d |

---

## 8. Feasibility Assessment

### 8.1 Feasibility: HIGH

| Factor | Assessment |
|--------|-----------|
| **Architecture compatibility** | RLinf's modular design (BasePolicy, env factory, worker system) cleanly accommodates new models and envs. WanEnv is an excellent template. |
| **Benchmark overlap** | Both target LIBERO — direct comparability, shared reward models, shared datasets. |
| **Model size** | Cosmos 2B < OpenVLA 7B — easier on memory. FSDP wrapping is straightforward for DiT blocks. |
| **Code reuse** | cosmos-policy provides clean utilities (get_action, latent injection, action extraction) that can be directly wrapped. |
| **RL algorithm** | DPPO is established for diffusion policies ([Ren et al. 2025](https://arxiv.org/abs/2409.00588)). Flow-matching log-prob is well-understood theoretically. |
| **Phase 1 risk** | Low — just wrapping cosmos as env, no diffusion RL needed. |
| **Phase 2 risk** | Medium — diffusion RL is newer, may need tuning. RWR fallback provides safety net. |

### 8.2 Key Risks

| Risk | Severity | Mitigation |
|------|----------|------------|
| Flow-matching log-prob noisy for PPO | **High** | Use K=4+ samples for variance reduction; RWR fallback; gradient clipping |
| Cosmos WM may produce lower quality rollouts than Wan for RL | Medium | Evaluate WM quality independently in Phase 1 |
| FSDP + diffusion training numerical instabilities | Medium | bf16, gradient clipping, learning rate warmup |
| Dependency version conflicts | Medium | Shared conda env; vendor cosmos code if needed |
| Action chunk size mismatch (policy=8, cosmos=16) | Low | Make chunk size configurable throughout pipeline |
| T5 embedding cache miss (new tasks) | Low | Pre-cache all LIBERO tasks; lazy computation for new tasks |

### 8.3 Compute Requirements

| Phase | GPUs | Wall Time |
|-------|------|-----------|
| Phase 0 (setup) | 1 × H100 | 1 week |
| Phase 1 (cosmos env) | 4-8 × H100 | 2-3 weeks dev + 1-2 days training |
| Phase 2 (DPPO) | 8-16 × H100 | 3-4 weeks dev + 3-5 days training |
| Eval (LIBERO-spatial) | 1 × H100 | ~2 hours |

---

## 9. Open Questions

1. **Which log-prob estimator works best?** Flow-matching (DPPO) vs. denoising chain (Pi0-style) vs. RWR — needs empirical comparison.

2. **Chunk-level vs step-level rewards?** Cosmos generates one future state per chunk. Is chunk-level reward sufficient for RL, or should we interpolate for step-level?

3. **Frozen vs co-trained world model?** Should we eventually co-evolve the world model with the policy (unfreeze cosmos WM weights)?

4. **LoRA for cosmos DiT?** Full fine-tuning of 2B params may be overkill for RL. LoRA on attention/FFN layers could reduce memory 4-8×.

5. **LIBERO-spatial first or all suites?** LIBERO-spatial (10 tasks) is simplest for initial validation. When to scale up?

6. **Cosmos value head vs external critic?** The built-in value may not be calibrated for RL. Should we add a separate value head?

---

## 10. Success Criteria

| Metric | Phase 1 | Phase 2 |
|--------|---------|---------|
| World model FID (vs real frames) | ≤ Wan baseline | N/A |
| RL training convergence | OpenVLA+CosmosWM converges | CosmosPolicy+DPPO converges |
| LIBERO-spatial success rate | ≥ 80% (validate WM quality) | ≥ 90% (match/improve on cosmos SFT 98.5%) |
| Training throughput | ≥ 50% of Wan pipeline | ≥ 30% of Wan pipeline |
| GPU memory per worker | ≤ 80GB (H100) | ≤ 80GB (H100) |

---

## 11. New File Structure

```
rlinf/
├── envs/
│   ├── __init__.py                                  # MODIFY: add cosmos_wm
│   ├── action_utils.py                              # MODIFY: add cosmos action prep
│   └── world_model/
│       └── world_model_cosmos_env.py                # NEW (Phase 1)
├── models/
│   ├── __init__.py                                  # MODIFY: add COSMOS_POLICY
│   └── embodiment/
│       └── cosmos_policy/
│           ├── __init__.py                          # NEW (Phase 2): model factory
│           ├── cosmos_rl_policy.py                  # NEW (Phase 2): BasePolicy impl
│           └── cosmos_data_utils.py                 # NEW: data format conversion
├── algorithms/
│   ├── advantages.py                                # MODIFY: register dppo
│   └── dppo.py                                      # NEW (Phase 2): DPPO loss
├── workers/
│   └── actor/
│       └── fsdp_actor_worker.py                     # MODIFY: add cosmos branch
examples/
└── embodiment/
    └── config/
        ├── env/
        │   └── cosmos_libero_spatial.yaml            # NEW (Phase 1)
        ├── cosmos_libero_spatial_grpo_openvlaoft.yaml # NEW (Phase 1)
        └── cosmos_libero_spatial_dppo.yaml            # NEW (Phase 2)
```

**Estimated total new code**: ~2,500-3,500 lines (excluding tests and configs).
