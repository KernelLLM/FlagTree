"""Launch a width worker by file path without importing the Triton compiler."""

if __name__ == "__main__":
    if __package__:
        from .generator.live_widths import main
    else:
        from generator.live_widths import main

    main()
