# logicFormer

Experimental Python project for training a causal transformer on on-the-fly generated logic-formula data.

## Setup

```powershell
uv sync --group dev
```

## Train

```powershell
uv run logicformer-train --max-steps 200 --eval-interval 50
```
