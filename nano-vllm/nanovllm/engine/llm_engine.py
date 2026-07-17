import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        seqs, is_prefill = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids, gpu_time_ms = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens, gpu_time_ms

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        prefill_total_ms = 0.0
        prefill_steps = 0
        decode_total_ms = 0.0
        decode_steps = 0
        decode_by_batch = {}  # batch_size → (steps, total_ms)
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens, gpu_time_ms = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
                prefill_total_ms += gpu_time_ms
                prefill_steps += 1
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
                decode_total_ms += gpu_time_ms
                decode_steps += 1
                bs = -num_tokens
                if bs not in decode_by_batch:
                    decode_by_batch[bs] = [0, 0.0]
                decode_by_batch[bs][0] += 1
                decode_by_batch[bs][1] += gpu_time_ms
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        if prefill_steps > 0:
            print(f"\n[GPU Timing] Prefill: {prefill_steps} steps, {prefill_total_ms:.1f}ms total, {prefill_total_ms/prefill_steps:.1f}ms avg/step")
        if decode_steps > 0:
            print(f"[GPU Timing] Decode:  {decode_steps} steps, {decode_total_ms:.1f}ms total, {decode_total_ms/decode_steps:.1f}ms avg/step ({1000/(decode_total_ms/decode_steps):.0f} tok/s GPU)")
            for bs in sorted(decode_by_batch.keys()):
                steps, t = decode_by_batch[bs]
                print(f"           batch={bs}: {steps} steps, {t:.1f}ms total, {t/steps:.1f}ms avg ({1000/(t/steps):.0f} tok/s per-step, {bs*1000/(t/steps):.0f} tok/s total)")
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
