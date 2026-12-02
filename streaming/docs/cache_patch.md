# vLLM 0.22.0 passthrough-cache correction

## What it changes

AdaCodec supplies P frames as dictionaries of five-channel residual/motion tensors. vLLM's parser treats them as passthrough multimodal inputs. In the reference 0.22.0 processor, `_cached_apply_hf_processor` bypasses its cache when either the cache is disabled **or any passthrough data exists**.

The correction replaces this exact guard:

```python
_, passthrough_data = self._get_hf_mm_data(inputs.mm_data_items)
if cache is None or passthrough_data:
```

with:

```python
if cache is None:
```

The remaining processor implementation is unchanged. P-frame items can then use the same UUID-keyed sender/receiver processor cache. The application's stable per-frame UUIDs identify the actual multimodal input, including P-frame time position and the residual/MV payload. Ordinary prefix/KV caching is a separate vLLM mechanism and remains enabled.

## Lifecycle and failure behavior

- `--cache-patch on` applies the correction before constructing `LLM`.
- vLLM 0.22.0 is required; prerelease/post-release variants are rejected.
- The expected source guard must occur exactly once. Closure-bearing methods and source drift are rejected before any class attribute is replaced.
- The compiled replacement reuses the original module's globals. The original method is retained on the replacement for restoration.
- Applying twice is idempotent.
- No vLLM file is written. Restarting the process removes the runtime correction. `restore_cache_patch()` can restore the method in the same process for controlled testing.

The method belongs to the processor base class, so the correction affects passthrough processing in that Python process. This service owns one engine; it is not intended to host unrelated model servers in the same process.

## Turning it off

Restart with `--cache-patch off`. This avoids the correction entirely and preserves the installed processor's behavior. Old P-frame inputs may then be reprocessed/resubmitted each turn. Application-level incremental decoding and ME caching still work, but that does not imply the same GPU/frontend latency.

Use `off` to diagnose the correction or inspect an unexpected installation. It does not bypass model/runtime compatibility checks or certify another vLLM version.

## Other cache handling

The data parser preserves per-item pixel tensors as a list rather than concatenating the full history before cache lookup. Small metadata tensors are concatenated. Both initial builder inputs and cache-reparse shapes are handled.

An append-only session retains decoded items and GOP state. On frame-prefix divergence, shrinkage, or changed preprocessing settings, the builder rebuilds the session. Failed turns do not commit partial state. P-frame UUIDs include the processed residual/MV payload, avoiding reuse when a frame's reference changes but its RGB image and position happen to remain the same.

Deleting a session removes application-side frame state. It does not explicitly purge vLLM's global prefix/KV or processor caches, whose entries follow vLLM's eviction policy. A fresh session ID creates a distinct multimodal cache namespace.
