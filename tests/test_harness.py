def test_project_root_imports_core_config():
    from core.config import BASE_DIR
    assert BASE_DIR.name == "SecureDigitalWallet"


def test_readme_documents_local_real_search():
    text = open("docs/README.md", encoding="utf-8").read()
    assert "SerpApi" in text
    assert "127.0.0.1" in text
    assert "ImgBB" not in text