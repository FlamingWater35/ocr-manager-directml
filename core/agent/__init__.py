"""The Subtitle Agent: an opt-in editing pass over an episode's finished OCR.

Nothing here imports Qt (the view layer reaches it through
`app.agent_controller`), nothing here touches the OCR model, and nothing here
writes the OCR output file. The agent reads the *committed* ASS a run
installed, keeps every cue's identity, order and centisecond timing, and
writes a separate draft and a separate export.

Modules
    model       Cue / Draft / StyleSpec / Preset / Connection, and their JSON
    ass_io      parse a finished ASS, and serialise a validated draft back
    glossary    term candidates from the subtitles and the optional novel,
                plus the durable series glossary
    novel       a local UTF-8/GB18030 text index and bounded excerpts
    prompt      the provider request, its strict response contract, validation
    provider    one OpenAI-compatible HTTP adapter, and a scripted fake
    secrets     Windows Credential Manager, with an environment override
    store       agent directories, atomic draft checkpoints, export targets
    runner      one background worker with the JobContext event contract
    job         the stages: snapshot, glossary, translate, style, checkpoint
"""