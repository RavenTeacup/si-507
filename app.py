"""Streamlit interface for the training-free Amazon-Book recommender."""
from pathlib import Path
import streamlit as st
import pandas as pd
from dataset import InteractionGraph, read_interactions
from recommender import GraphRecommender, KNNRecommender
from evaluation import evaluate
from ranking import top_k_heap

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Amazon Book Explorer', layout='wide')


@st.cache_resource
def load_graph():
    """Cache the read-only training graph for interactive queries."""
    return InteractionGraph(read_interactions(ROOT / 'data/train.txt'))


def main():
    """Render four distinct modes for exploring the same training graph."""
    graph = load_graph()
    st.title('Amazon Book Explorer')
    st.caption('Implicit-feedback recommendations • Book IDs only • No model training')
    page = st.sidebar.radio('Explore', ['Overview', 'Search', 'Recommendations', 'Evaluation'])
    if page == 'Overview':
        a, b, c, d = st.columns(4)
        a.metric('Training users', f'{len(graph.user_ids):,}')
        b.metric('Training books', f'{len(graph.book_ids):,}')
        c.metric('Interactions', f'{graph.interaction_count:,}')
        d.metric('Density', f'{graph.density:.4%}')
        st.subheader('Most interacted-with books')
        popular = top_k_heap({b: len(u) for b, u in graph.book_users.items()}, 10)
        st.bar_chart(pd.DataFrame(popular, columns=['Book ID', 'Users']).assign(**{'Book ID': lambda x: x['Book ID'].astype(str)}).set_index('Book ID'))
        st.info('IDs are anonymized. The data does not include titles, ratings or timestamps.')
    elif page == 'Search':
        kind = st.radio('Search by', ['User', 'Book'], horizontal=True)
        selected = int(st.number_input(f'{kind} ID', min_value=0, step=1))
        if kind == 'User':
            if selected not in graph.user_books:
                st.warning('User not found in training data.')
            else:
                books = sorted(graph.user_books[selected])
                st.write(f'{len(books)} historical books')
                st.dataframe(pd.DataFrame({'Book ID': books}), hide_index=True)
        elif selected not in graph.book_users:
            st.warning('Book not found in training data.')
        else:
            st.write(f'{len(graph.book_users[selected])} interacting users')
            st.dataframe(pd.DataFrame({'User ID': sorted(graph.book_users[selected])}), hide_index=True)
            st.subheader('Similar books by cosine similarity')
            st.dataframe(pd.DataFrame(KNNRecommender(graph).similar_books(selected, 10), columns=['Book ID', 'Cosine similarity']), hide_index=True)
    elif page == 'Recommendations':
        user = int(st.number_input('User ID', min_value=0, step=1))
        method = st.radio('Algorithm', ['Three-hop graph', 'Item-based KNN'], horizontal=True)
        k = st.slider('Number of recommendations', 1, 30, 10)
        neighbors = st.slider('KNN neighbors per seed book', 1, 50, 20) if method == 'Item-based KNN' else 20
        if st.button('Recommend'):
            if method == 'Three-hop graph':
                model = GraphRecommender(graph)
                rows = [(b, s, model.explain(user, b)) for b, s in model.recommend(user, k)]
            else:
                rows = KNNRecommender(graph, neighbors).recommend_with_evidence(user, k)
            if not rows:
                st.warning('No candidates: unknown user, empty history, or no unseen positive-score books.')
            else:
                st.dataframe(pd.DataFrame([(b, s) for b, s, _ in rows], columns=['Book ID', 'Score']), hide_index=True)
                st.caption('Scores are method-specific, not probabilities; they cannot be compared directly across methods.')
                for book, score, evidence in rows:
                    with st.expander(f'Why book {book}?'):
                        for seed, value in evidence:
                            if method == 'Three-hop graph':
                                st.write(f'User {user} → Book {seed} → User {value} → Book {book}')
                            else:
                                st.write(f'Historical book {seed}: cosine similarity {value:.4f}')
                        if method == 'Three-hop graph':
                            st.caption(f'{score} total paths; showing up to five examples.')
    else:
        st.subheader('Offline evaluation')
        st.caption('Same seeded sample for both methods; held-out books never enter the training graph.')
        k = st.slider('Evaluation K', 1, 30, 10)
        sample = st.slider('Sample size', 5, 100, 30, step=5)
        if st.button('Run evaluation'):
            with st.spinner('Computing both methods...'):
                report = evaluate(graph, read_interactions(ROOT / 'data/test.txt'), k=k, sample_size=sample)
            st.write(f"Eligible users: {report['eligible_users']:,}; excluded: {report['excluded_users']:,}; evaluated: {len(report['sample_users'])}; seed: {report['seed']}")
            frame = pd.DataFrame(report['results']).set_index('method')
            st.dataframe(frame)
            st.bar_chart(frame[['precision', 'recall', 'ndcg']])
            st.caption('Latency measures recommendation generation only, not graph/model setup or rendering. Sample results are not full-population estimates with confidence intervals.')


if __name__ == '__main__':
    main()
