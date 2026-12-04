# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# Apache-2.0 License Copyright (c) UChicago Argonne LLC, operator of Argonne National Laboratory.

# DeepSpeed Team

from deepspeed.runtime.checkpoint_engine.checkpoint_engine import \
    CheckpointEngine, CheckpointCommitInfo

ENGINE_NAME = "DataStatesCheckpointEngine"


class DataStatesCheckpointEngine(CheckpointEngine):

    def __init__(self, deepspeed_config, rank, casync=False):
        super().__init__(deepspeed_config)
        self.commit_info = None
        self.ckpt_engine = None
        try:
            from datastates import CheckpointEngine as DataStatesEngine
            self.ckpt_engine = DataStatesEngine(deepspeed_config, rank, casync=casync)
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
            # lsb16 layout: exact extract/merge pipeline for the fp32 master
            # tensors (see cmpckp plan_extract_move.md).
            self._lsb16_pipe().extract_save(state_dict, path,
                                            scheme=scheme or 'fp16',
                                            hot_backup=hot_backup)
            return
        # This engine saves everything uncompressed (plain) already, so the
        # ``plain`` flag of the async layout is a no-op; it is accepted for
        # API parity with the casync engine.
        self.ckpt_engine.save(state_dict, path, hot_backup=hot_backup)

    def load(self, path: str, map_location=None):
        if 'optim_states_lsb16' in path:
            return self._lsb16_pipe().extract_load(path, map_location=map_location)
        return self.ckpt_engine.load(path, map_location)

    def merge_fp32_master(self, loaded, high_map, out_map=None):
        """GPU merge of the extracted master streams into exact fp32 tensors."""
        return self._lsb16_pipe().merge_master(loaded, high_map=high_map,
                                               out_map=out_map)

    def rebuild_lsb16(self, loaded, merged, map_location=None):
        """Reconstruct the nested state_dict from a loaded lsb16 handle."""
        return self._lsb16_pipe().rebuild(loaded, merged,
                                          map_location=map_location)

    def lsb16_profile(self):
        """Timing profile of the last extract_save() / merge_master() call."""
        pipe = getattr(self, '_lsb16_pipeline', None)
        return pipe.profile if pipe is not None else None

    def _lsb16_pipe(self):
        if getattr(self, '_lsb16_pipeline', None) is None:
            from datastates.engines.engine_extract import Lsb16Pipeline
            self._lsb16_pipeline = Lsb16Pipeline(self.ckpt_engine)
        return self._lsb16_pipeline

    def commit(self, info: CheckpointCommitInfo):
        if info is None:
            return
        # assert info == self.commit_info
        self.ckpt_engine.wait(persist=True)
        self.commit_info = None
        return True
    def wait(self, persist=True):
        self.ckpt_engine.wait(persist=persist)

    def release_hot_weights(self, paths, unlink=False):
        """Release the hot-weights shared-memory segments for ``paths``.

        Called by ``DeepSpeedEngine.release_hot_weights()`` at the end of the
        training task: every rank drops its local mapping, and only the rank
        passing ``unlink=True`` (rank 0) removes the segment names from
        /dev/shm so the hot backup cannot leak across runs."""
        self.ckpt_engine.release_hot_weights(list(paths), bool(unlink))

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
