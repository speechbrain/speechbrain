import os


def test_split_native_audio_path(tmp_path):
    from speechbrain.utils.data_utils import split_path
    from speechbrain.utils.fetching import FetchFrom, FetchSource, fetch

    audio = tmp_path / "example.wav"
    audio.touch()
    for path in (str(audio), audio, FetchSource(FetchFrom.LOCAL, str(audio))):
        parent, name = split_path(path)
        assert name == audio.name
        assert fetch(name, parent) == audio
    assert split_path(audio.name) == ("./", audio.name)


def test_split_remote_audio_paths():
    from speechbrain.utils.data_utils import split_path
    from speechbrain.utils.fetching import FetchFrom, FetchSource

    for kind, parent in (
        (FetchFrom.URI, "https://example.org/audio"),
        (FetchFrom.HUGGING_FACE, "org/model"),
    ):
        assert split_path(parent + "/clip.wav") == (parent, "clip.wav")
        source, name = split_path(FetchSource(kind, parent + "/clip.wav"))
        assert source == FetchSource(kind, parent)
        assert name == "clip.wav"


def test_get_all_files_exclude_and(tmpdir):
    from speechbrain.utils.data_utils import get_all_files

    names = ["a.wav", "b.wav", "c.wav"]
    for name in names:
        tmpdir.join(name).write("")

    for excluded in names:
        found = get_all_files(str(tmpdir), exclude_and=[excluded])
        assert sorted(os.path.basename(f) for f in found) == [
            name for name in names if name != excluded
        ]
