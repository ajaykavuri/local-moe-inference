# Blog notes

Raw data and older file names: see [the index of the reports](README.md#raw-data-and-older-file-names).

Raw material, not a draft. All numbers: MacBook Pro M4 Pro, 24 GB, `flint-mixed-3-4bit`, 3.3 GB of RAM for experts, plugged in, unless a line says otherwise.

## The setup
- Flint is a mixture-of-experts model: 47 of its 49 layers have 256 small networks (experts) each, and a token uses 6 per layer
- Fully loaded it takes about 17 GB, which leaves little room on a 24 GB laptop
- Idea: keep the rest of the model in RAM, leave the experts on the SSD, fetch them when Flint asks
- Rule from day one: output identical, bit for bit, to the fully loaded model. Everything is about time, never quality

## The progression (ms per token)
- 567: first version, no cache
- 119: expert cache, one file per layer with each expert in one piece (measured on battery)
- 100: GPU kept awake (same battery session as the 119)
- 95: the same setup in the later benchmarks, plugged in; the "Sprint 2 engine"
- 71: reading ahead one layer
- 61: reading ahead two layers, sorted queue, 2 reader threads
- 57: drafting with a small model
- 57.2: drafting with a head start (in those runs: 60.3 without drafting, 58.1 with ordinary drafting)
- That is about 17 tokens per second
- For comparison: 14 fully loaded. We did not beat RAM, we made it optional
- The rows come from different benchmark sets, so compare neighbours, not the ends to the decimal
- With 8.3 GB for experts (half of them): 59.7 without prefetch, 47.4 reading ahead one layer, 42.8 reading ahead two
  - Then drafting: 43.4 → 35.7 in its own runs, 28 tokens per second
  - Then letting the GPU wait inside a kernel: 43.0 → 35.3 without drafting, **31.4** with it, 32 tokens per second. Our record
  - The old best measured 36.4 in those same runs, so the fair step is 36.4 → 31.4
- The same trick at 3.3 GB: 58.7 → 57.2 with drafting, 61.9 → 59.8 without
- Last sprint, full model: **8.3 GB 31.2 → 22.5 ms (44 tokens per second), 3.3 GB 57.1 → 43.8 ms**
  - Biggest step: a lossless compact format for the experts plus our own multiply, 29.0 → 24.9
  - The rest: less work between passes, and no idle memory (word vectors on the SSD, prompts borrow cache rows)
  - All 444 full-model tests still identical, bit for bit
  - Side effect: at 3.3 GB drafting no longer helps; the waiting it fixed is gone

## What worked
- **Cache**
  - The well-known eviction rules are within a few points of each other (50–53% found in RAM)
- **Keeping the GPU awake**
  - While waiting for the SSD the chip powers down, and the next work runs about half as fast
  - Tiny throwaway jobs during the wait: 119 → 100 ms
  - Costs energy, so it is off on battery
  - **Credit: the observation is from Bevy (2611.04794)**
- **Asking the next layer early**
  - The numbers that decide a layer's experts are nearly finished one layer before
  - Predicts 91% of the next layer's experts in 8 guesses; 95 → 71 ms
  - Not new: HOBBIT (2411.01433), Hugging Face expert streaming
- **Looking two layers ahead**
  - Needed-now reads always go first; guesses are withdrawn when a better one arrives
  - 2 threads reading instead of 16: with 16, a sure read waits behind a crowd of guesses
  - 71 → 61 ms; the 2 threads alone already give 63.5
- **Drafting** (speculative decoding: a small model guesses the next words, Flint checks them in one go)
  - The usual arithmetic breaks here: checking one more token costs about 43 ms (its experts must be fetched), producing one costs about 60
  - So a guess must be right about 3 times in 4 to break even; only check guesses the small model is sure of
  - Sprint 2 engine: 95.0 → 76.9 ms (−19%). Best engine: about −5% (interval −8 to −1%, 10 repeats)
  - With 8.3 GB it gains far more: 18% instead of 5%. The expectation beforehand was the opposite
  - Why: an extra guess costs 19 ms instead of 43, because its experts are more often in RAM; it has to be right a bit less than half of the time instead of three in four
  - Head start: no effect at 8.3 GB
  - It costs energy: 11% more per token for the whole chip (0.514 vs 0.461 J), about 21% more for the GPU alone (0.277 vs 0.228 J)
  - The stopping rule is not new: EVICT (2605.00342), DraftExpert (2607.24434)
- **Head start**
  - When drafting begins, the next word is already known; only the ones after it are guesses
  - So send it ahead to the first expert layer, let the SSD start, draft meanwhile
  - 57.2 ms against 58.1 for plain drafting. Too small to be certain (−1.5%, interval −3.4 to +0.4%)
  - Against no drafting it is a clear gain: −5% (interval −9 to −1.5%)
- **Letting the GPU wait inside a kernel** (instead of stopping it at each of the 47 expert layers)
  - Before: the GPU stops, the CPU looks up the experts, the GPU is started again; about 9 ms per pass lost
  - Now: a tiny kernel spins until the CPU says where the experts are; three layers are always queued behind it
  - 8.3 GB: −18% without drafting; with drafting −13.5% against the old best (interval 10 to 17%)
  - 3.3 GB: only −3%, because the saved time turns into waiting for the SSD
  - Makes the head start useless
  - Trap: the CPU saw nothing until the kernel ended; it took the coherent-memory trick from MLX's own fences
  - Trap: MLX stops accepting work when more than 10 pieces are pending; behind a closed gate that is a deadlock
  - Safety net: a gate gives up after half a second and the pass is repeated the old way
  - Probably costs GPU energy (0.264 vs 0.229 J per token, very noisy)
  - Relies on an undocumented Metal feature
  - **Credit: the spinning gate is from nanoattention (github.com/justrach/nanoattention), once per token there; the memory part is MLX's fence**

- **The chat** (`python -m chat`)
  - 31 ms per token at 8.3 GB, 56 at 3.3 GB; first word after 0.4 / 0.6 s; the chat layer itself costs nothing measurable
  - Real chats draw tokens at random instead of taking the likeliest; then drafting helps less: −8% at 8.3 GB, nothing at 3.3 GB
  - Trick: the random number belongs to the position in the text, so the text is the same with and without drafting
  - Trap: Flint can end its turn by writing the start of *your* next message; feed that and it appears twice

## What didn't work
- **A crystal ball for the cache** (evict what the drafts say is not needed soon)
  - Found in RAM: 55% with what the engine uses, 56% best without drafts, 57.5% with drafts, 75% perfect
  - Drafts close 8% of the gap to perfect; the goal was 33%
  - Even the *true* experts of the next 8 tokens close only 33%
- **Drafting inside every SSD wait** (the original idea of the sprint)
  - The waits are about 80 pieces per token, half under 0.3 ms; one drafted token needs about 13–16 ms of work
  - Best engine: 7% slower, 64.8 vs 60.3 ms
  - Sprint 2 engine, with long waits: 3% faster, 92.1 vs 95.1 ms
- **The Neural Engine**
  - The small drafting model runs entirely on it: 6 ms per block, as accurate as on the GPU
  - Trap: the first version returned only zeros, because the model's numbers overflowed the chip's 16-bit format; dividing by 16 fixed it
  - Flint got 10 ms per token slower while it ran. Cause unknown; shared memory bandwidth is a suspect, not tested
  - Flat out it drafts for a fifth of the GPU's energy (0.029 vs 0.160 J per block); with pauses in between, nearly the same (0.070 vs 0.081 J)
  - Even so, best case is 2% less energy per token, because the draft is a small part of the total
- **Asking the draft model which experts come next** (my idea)
  - It does know: 60% of the coming token's experts in 8 guesses, against 43% from Flint's own last state
  - Simulated, it still makes things 3.5 ms slower: the SSD is already busy, and the small model takes RAM from the cache
  - Even perfect, free predictions would save only about 8%
- **Compressing the attention cache**
  - Every compressed format was rejected on quality

## The thread through all of it
- Most of these ideas compete for the same waiting time; prefetching took most of it
- The same drafting saves 19% on the older engine and about 5% on the best one
- Savings do not add up when they fix the same problem

## Side stories
- **The bug that froze the GPU**
  - Long prompts locked up the GPU about once in 28; no wrong output, just a dead program
  - Drafting and prefetching were blamed first; both innocent
  - Trigger: handing the GPU the next prompt chunk before the last one was done
  - After switching that off: 308 long prompts clean, same speed
  - Root cause unknown; oMLX saw the same error on another Mac (issue 4224)
- **Same bits, really?**
  - Checking several tokens at once changes the last bit, because the GPU adds in another order
  - First try: 7 of 396 tokens differed
  - Fix: find the two places that matter and feed them one row at a time
  - Final run on the real model: 20 prompts, 4 drafting setups, 80 of 80 identical to the fully loaded model (tokens, logits, expert choices)
  - Whole test suite: 622 tests, all passed
- **Long prompts:** 1,123 tokens took 50 s in the first version, under 4 s now

## What can be claimed as new
- Mostly nothing: caching, predicting, drafting with cached experts, stopping by cost and evicting by drafts all have papers
- Head start: no paper found that does exactly this, but not all were read in full. Say it that way
- Safe claim: one laptop, one user, exact outputs, all the numbers including the bad ones

## A lead that was wrong
- "Evicting by which experts usually follow the ones just used gives 11% fewer misses": taken back on 2026-12-30
- That simulator underrated our own cache rule. The one that matches the engine shows no real difference (found in RAM: 55.9 vs 55.2% at 3.3 GB, 82.6 vs 82.8% at 8.3 GB)

## Papers to credit
- Drafting for offloaded experts: MoE-SpeQ 2511.14102, SP-MoE 2510.10302, SpecMoEOff 2508.21706, DraftExpert 2607.24434
- Drafting with cached experts: SpecMoE 2604.10152, CCAMoE 2611.28550
- Drafting while checking: PEARL 2408.11850
- Eviction: MoE-SpAc 2603.09983, SpecMD 2602.03921, SeqMoE 2609.12978, 2611.15842, FlashMoE 2601.17063, MoE-Infinity 2401.14361
- Predicting experts: ST-MoE 2606.15453, Speculating Experts 2603.19289, SPICE 2608.21240
- The draft model: DFlash 2602.06036 and Flint-DFlash2; speculative decoding itself: 2211.17192
- Neural Engine: Mirror Speculative Decoding 2510.13161, NPUMoE 2604.18788, Orion 2603.06728

## Where the details are
- `reports/sprint5_chat.md`, `gpu_handoff.md`, `gpu_idle_slowdown.md`, `sprint3_predictors.md`, `sprint4_drafting.md`, `sprint4_eviction.md`, `sprint4_draft_experts.md`, `sprint4_ane_draft.md`, `gpu_lockup.md`, `sprint3_kv.md`
