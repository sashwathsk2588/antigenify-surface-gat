def pytest_addoption(parser):
    parser.addoption(
        "--run-providers",
        action="store_true",
        default=False,
        help="run the external scientific-provider integration gate",
    )
