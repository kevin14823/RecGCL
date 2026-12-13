# MovieLens recommendation demo

Start the recommendation API using the MovieLens snapshot as described in [the serving guide](../serving/README.md). In a second terminal at the repository root:

```sh
python -m pip install -r demo/requirements.txt
python -m streamlit run demo/streamlit_app.py
```

Open the local URL printed by Streamlit. Choose a raw user ID and an MMR weight, then select **比較片單**. The demo joins API results to the bundled MovieLens movie titles, years and genres. Each reranked movie shows its original rank or a new-entry label. For cold users it displays a single popularity list. Set `RECGCL_API_URL` to use an API other than `http://127.0.0.1:8000`. Use a MovieLens snapshot to match the bundled movie catalog.
