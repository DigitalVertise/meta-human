from avatarbench.failures import FailureClass, classify, next_mutation


def test_classifies_cuda_oom():
    assert classify("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB") is FailureClass.OOM


def test_classifies_oom_killer_exit_code():
    assert classify("process died", exit_code=137) is FailureClass.OOM


def test_classifies_flash_attention_build():
    assert classify("ModuleNotFoundError: No module named 'flash_attn'") is FailureClass.ATTENTION_BUILD


def test_classifies_multi_gpu():
    assert classify("torchrun: NCCL error, world size 8") is FailureClass.MULTI_GPU


def test_classifies_weights_fetch():
    assert classify("401 Client Error: Unauthorized for url") is FailureClass.WEIGHTS_FETCH


def test_classifies_transient_http():
    assert classify("HTTP 503 Service Unavailable") is FailureClass.TRANSIENT


def test_classifies_cold_start_before_transient():
    assert classify("model is loading, please retry") is FailureClass.COLD_START


def test_classifies_input_modality():
    assert classify("unsupported input: expected a driving video") is FailureClass.INPUT_MODALITY


def test_unknown_is_the_default():
    assert classify("something nobody predicted") is FailureClass.UNKNOWN


def test_ladder_walks_once_per_mutation_then_exhausts():
    applied: set = set()
    names = []
    while True:
        mutation = next_mutation(FailureClass.ATTENTION_BUILD, applied)
        if mutation is None:
            break
        applied.add(mutation.name)
        names.append(mutation.name)
    assert names == ["attention_xformers", "attention_sdpa", "attention_eager"]


def test_oom_ladder_lowers_resolution_first():
    mutation = next_mutation(FailureClass.OOM, set())
    assert mutation is not None
    assert mutation.apply({"resolution": "720p"})["resolution"] == "480p"


def test_input_modality_mutation_swaps_kind():
    mutation = next_mutation(FailureClass.INPUT_MODALITY, set())
    assert mutation is not None
    assert mutation.apply({"input_kind": "still"})["input_kind"] == "driving_video"
    assert mutation.apply({"input_kind": "driving_video"})["input_kind"] == "still"


def test_incompatible_has_no_recovery():
    assert next_mutation(FailureClass.INCOMPATIBLE, set()) is None


def test_space_gpu_quota_is_incompatible_not_unknown():
    error = "AppError: The requested GPU duration (180s) is larger than the maximum allowed"
    assert classify(error) is FailureClass.INCOMPATIBLE
