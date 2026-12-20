import sonalith


def test_version() -> None:
    """
    バージョンが設定されていることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # バージョンの確認
    assert sonalith.__version__
