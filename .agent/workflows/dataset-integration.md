# Dataset integration workflow

- **Goal:** Canonical task/splits contributed and intended research use.
- **Relevant package boundaries:** Adapter only; native schema must not escape datasets.
- **Expected files:** Adapter, registry, fixture, tests, README/license notes.
- **Risks:** Redistribution, label ambiguity, duplicates, split leakage, unstable IDs.
- **Implementation steps:** License review → schema audit → mapping/provenance → fixture → registry → conversion.
- **Tests:** Success, unknown label, provenance, stable IDs, duplicates, leakage.
- **Commands run:** `tinysec-data convert`, `validate`, `stats`, relevant tests.
- **Documentation changes:** Source/license/redistribution and exact commands.
- **Open issues:** Record uncertain terms and block redistribution when necessary.
