# Social Media Sentiment API

Give it a public Bluesky or X handle. It reads the profile's recent posts, scores each one as positive, neutral or negative, and returns a summary. Use it from the web page or as a JSON API.

![The web page showing the sentiment of a profile's latest posts](docs/screenshot.png)

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/Shotbylu/Social-Media-Sentiment-Analysis-API.git
cd Social-Media-Sentiment-Analysis-API
uv run uvicorn app.main:app
```

Open <http://localhost:8000>. The first start downloads the model, about 130 MB. Bluesky works straight away, with no account or key.

Or use Docker:

```bash
docker build -t sentiment .
docker run -p 8000:8000 sentiment
```

## API

`GET /api/v2/profiles/{source}/{handle}/sentiment`

| Parameter | Value |
| --- | --- |
| `source` | `bluesky` or `x` |
| `handle` | The profile's handle, with or without `@` |
| `limit` | How many recent posts to score, 1 to 50. Default 20 |

```bash
curl "http://localhost:8000/api/v2/profiles/bluesky/bsky.app/sentiment?limit=1"
```

```json
{
  "source": "bluesky",
  "handle": "bsky.app",
  "analyzed": 1,
  "counts": {
    "negative": 0,
    "neutral": 1,
    "positive": 0
  },
  "score": 0.105,
  "posts": [
    {
      "text": "No cheating. Share the last photo of the sky from your camera roll.",
      "url": "https://bsky.app/profile/bsky.app/post/3n4xmoj7k2c26",
      "created_at": "2026-12-18T18:27:26.546Z",
      "label": "neutral",
      "probabilities": {
        "negative": 0.042,
        "neutral": 0.811,
        "positive": 0.147
      }
    }
  ]
}
```

`score` is the average of P(positive) − P(negative) across the posts, from −1 to 1. Reposts and posts without text are left out.

Errors return a `detail` message with one of these codes: `403` posts not public, `404` profile not found, `422` invalid input, `502` the social network failed, `503` rate limited or X not set up. Interactive documentation is at `/docs`.

## Use X

X has no free API access. Create an app in the [X developer console](https://console.x.com), add credits, and start the server with its bearer token:

```bash
X_BEARER_TOKEN=your-token uv run uvicorn app.main:app
```

X charges for every post and profile read. This API has no login or rate limit of its own, so put one in front of it before you expose a server with an X token to the internet. Otherwise anyone who finds it can spend your credits.

## The model

Scoring uses [twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) by Cardiff NLP, in the quantized [ONNX version](https://huggingface.co/Xenova/twitter-roberta-base-sentiment-latest) by Xenova. It runs on the CPU, on your own machine. No post text is sent to a third party, and nothing is stored.

Measured on 400 random tweets from the [TweetEval](https://github.com/cardiffnlp/tweeteval) test set:

| Task | Accuracy | Macro recall |
| --- | --- | --- |
| Positive, neutral or negative | 75.8% | 74.5% |
| Positive vs negative only | 93.7% | 92.8% |

Run `uv run python scripts/evaluate.py` to repeat the measurement. It takes about a minute on a laptop.

### Limits

- The model reads English. Scores for other languages are not reliable.
- It can miss sarcasm, and it judges each post without its images or thread.
- Scores describe wording. They are not a measure of anyone's mental health or emotional state.
- Bluesky profiles that ask not to be shown to logged-out visitors are not scored.

## Develop

```bash
uv run pytest
uv run ruff check .
uv run ruff format .
```

| Path | Contents |
| --- | --- |
| `app/main.py` | Routes and response format |
| `app/sources.py` | Bluesky and X clients |
| `app/model.py` | Sentiment model |
| `app/index.html` | Web page |

## License

Code: [MIT](LICENSE). Model: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), Cardiff NLP.
