# Neural Text Generator — GRU vs LSTM

Character-level text generation using recurrent neural networks (GRU and LSTM), trained on Shakespeare. Includes training, generation, benchmarking, and visualization scripts.

## Results

| Model    | Parameters | Val Loss | Perplexity | Accuracy |
|----------|-----------|----------|------------|----------|
| GRU 512  | 4,794,433 | 1.4100   | 4.10       | 56.76%   |
| LSTM 512 | 6,370,369 | 1.4177   | 4.13       | 56.54%   |

**GRU wins** — better performance with 1.57M fewer parameters.

## Project Structure

```
├── src/
│   ├── articleGenerator3.py   # GRU model training
│   ├── articleGeneratorLSTM.py # LSTM model training
│   ├── generate.py            # Text generation (interactive or batch)
│   ├── benchmark.py           # GRU vs LSTM comparison
│   ├── generate_graphs.py     # Visualization
│   └── preprocess.py          # Data preprocessing
├── data/
│   └── processed/             # train / val / test splits + vocab
├── graphs/                    # Benchmark charts
├── models/                    # Saved .pt models (not tracked)
└── benchmark_results.txt      # Full benchmark report
```

## Requirements

```bash
pip install torch numpy
```

Tested on Apple Silicon (MPS). Falls back to CPU automatically.

## Usage

### Train

```bash
# GRU
python src/articleGenerator3.py --hidden_size 512 --num_layers 3 --max_epochs 20000

# LSTM
python src/articleGeneratorLSTM.py --hidden_size 512 --num_layers 3 --max_epochs 20000
```

### Generate text

```bash
# Interactive mode
python src/generate.py --model models/gru_512_model.pt --hidden_size 512 --num_layers 3 --interactive

# Single generation
python src/generate.py --model models/gru_512_model_traced.pt --length 400 --temperature 0.8
```

`--temperature` controls randomness: lower = more predictable, higher = more creative.

### Benchmark

```bash
python src/benchmark.py
```

### Preprocess data

```bash
python src/preprocess.py --input your_text.txt
```

## Sample output (GRU, prompt: "The king")

```
The king comes.
Good lord, I do what you have no loss
This is a welcome, dear sister; therefore,
Would more than a fool and put of justice,
Are the less, which have ready to the punish;
```

## Key findings

- GRU generalizes better on small datasets due to its simpler gating (2 gates vs 3 for LSTM)
- LSTM would likely outperform GRU on larger datasets or longer sequences
- TorchScript export included for optimized inference
