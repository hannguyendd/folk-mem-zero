def test_mcp_module_imports():
    import app.mcp.server as srv
    assert hasattr(srv, "mcp")
    assert hasattr(srv, "memory")
