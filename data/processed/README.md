# Evaluation splits

These JSONL files are the paper evaluation sets and are self-contained: each row already includes the dialogue `context`. PersonaMem 128K contains the **first 150** curriculum queries (the `--limit 150` split). All six files use the same schema: `prompt`, `context`, `extra_info`, `reward_model`, `data_source`.
