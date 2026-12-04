# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# Apache-2.0 License Copyright (c) UChicago Argonne LLC, operator of Argonne National Laboratory.

# DeepSpeed Team

from deepspeed.runtime.checkpoint_engine.checkpoint_engine import \
    CheckpointEngine, CheckpointCommitInfo
import time
import torch


ENGINE_NAME = "CasyncEngine"


def profile_tensor(state_dict):
    all_max, all_p_min, all_min, all_abs_mean = [], [], [], []
    
    def collect_stats(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                collect_stats(v)
        elif isinstance(obj, list):
            for item in obj:
                collect_stats(item)
        elif isinstance(obj, torch.Tensor) and obj.numel() > 1200:
            t = obj.detach().float()
            all_max.append(t.max().item())
            all_min.append(t.min().item())
            all_p_min.append(t.abs().min().item())
            all_abs_mean.append(t.abs().mean().item())
            if t.abs().mean().item() > 0.01:
                print(obj)
        else:
            pass
    
    collect_stats(state_dict)
    
    if all_max:
        print(f"[PROFILE] max: {sum(all_max)/len(all_max):.6f}, "
              f"[PROFILE] positive min: {sum(all_p_min)/len(all_min)}, "
              f"[PROFILE] min: {sum(all_min)/len(all_min):.6f}, "
              f"[PROFILE] abs_mean: {sum(all_abs_mean)/len(all_abs_mean):.6f}")
        look_up_sign = sum(all_abs_mean)/len(all_abs_mean)
    else:
        print("[PROFILE] No tensors found in optimizer state.")
class CasyncEngine(CheckpointEngine):

    def __init__(self, deepspeed_config, rank):
        super().__init__(deepspeed_config)
        self.deepspeed_config = deepspeed_config
        self.commit_info = None
        self.rank = rank
        self.ckpt_engine = None
        try:
            from datastates import CheckpointEngine as DataStatesEngine
            self.ckpt_engine = DataStatesEngine(deepspeed_config, rank)
        except ImportError:
            raise RuntimeError("Please install DataStates from https://github.com/DataStates/datastates-llm.")
        except Exception as e:
            raise RuntimeError(f"An error occurred while initializing DataStates Checkpoint Engine: {e}")

    def __del__(self):
        self.cleanup()

    def create(self, info: CheckpointCommitInfo):
        self.commit_info = info
        return None

    def save(self, state_dict, path: str, hot_backup=False, plain=False,
             lsb16=False, scheme=None):
        if lsb16:
            # lsb16 layout: fp32 master tensors stored via the exact
            # extract/merge pipeline (fp16 flag2 or bf16 flag scheme), all
            # other tensors plain; see cmpckp plan_extract_move.md.
            self._lsb16_pipe().extract_save(state_dict, path,
                                            scheme=scheme or 'fp16',
                                            hot_backup=hot_backup)
        elif self._lsb16_layout_enabled() and 'model_states' in path:
            # lsb16 layout: the model-weights file carries the 16-bit high
            # container of the merge and must round-trip bit-exactly, so it is
            # saved plain instead of going through the lossy coalition_save.
            self.ckpt_engine.save_(state_dict, path, hot_backup=hot_backup)
        elif plain:
            # async plain layout: optimizer states saved uncompressed so the
            # background prefetch does only host I/O (no GPU decompression).
            self.ckpt_engine.save_(state_dict, path, hot_backup=hot_backup)
        else:
            self.ckpt_engine.coalition_save(state_dict, path, hot_backup=hot_backup)


    def load(self, path: str, map_location=None):
        if 'optim_states_lsb16' in path:
            # lsb16 layout: pure host restore of the extracted streams
            # (lsb16 + flag heads + tail); the GPU merge runs at apply time via
            # merge_fp32_master().
            return self._lsb16_pipe().extract_load(path, map_location=map_location)
        if self._lsb16_layout_enabled() and 'model_states' in path:
            # lsb16 layout: the model-weights file is plain (bit-exact high
            # container), route to the plain load instead of split_load.
            return self.ckpt_engine.load(path, map_location)
        if 'optim_states_plain' in path:
            # async plain layout: restore uncompressed optimizer states
            # (tensors reference the engine's host pool, zero GPU work).
            return self.ckpt_engine.load(path, map_location)
        return self.ckpt_engine.split_load(path, map_location)

    def merge_fp32_master(self, loaded, high_map, out_map=None):
        """GPU merge of the extracted master streams into exact fp32 tensors.
        Runs on the caller (main) thread at apply time."""
        return self._lsb16_pipe().merge_master(loaded, high_map=high_map,
                                               out_map=out_map)

    def rebuild_lsb16(self, loaded, merged, map_location=None):
        """Reconstruct the nested state_dict from a loaded lsb16 handle."""
        return self._lsb16_pipe().rebuild(loaded, merged,
                                          map_location=map_location)

    def lsb16_profile(self):
        """Timing profile of the last extract_save() / merge_master() call
        (None when the lsb16 pipeline was never used)."""
        pipe = getattr(self, '_lsb16_pipeline', None)
        return pipe.profile if pipe is not None else None

    def _lsb16_pipe(self):
        if getattr(self, '_lsb16_pipeline', None) is None:
            from datastates.engines.engine_extract import Lsb16Pipeline
            self._lsb16_pipeline = Lsb16Pipeline(self.ckpt_engine)
        return self._lsb16_pipeline

    def _lsb16_layout_enabled(self):
        cfg = getattr(self.deepspeed_config, 'datastates_config', None)
        return bool(getattr(cfg, 'lsb16', False)) if cfg is not None else False


    
    def wait(self, persist=True):
        self.ckpt_engine.wait(persist=persist)

    def commit(self, info: CheckpointCommitInfo):
        if info is None:
            return
        # assert info == self.commit_info
        self.ckpt_engine.wait(persist=True)
        self.commit_info = None
        return True

    def cleanup(self):
        self.commit(self.commit_info)
        if self.ckpt_engine:
            self.ckpt_engine.wait(persist=True)
            del self.ckpt_engine

    def is_decoupled(self):
        return True

    def supports_async_load(self):
        return True

    def supports_hot_backup(self):
        return True

    def preserves_storage_sharing(self):
        return False
