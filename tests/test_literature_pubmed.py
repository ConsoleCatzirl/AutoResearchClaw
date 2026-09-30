# pyright: reportPrivateUsage=false
"""PubMed/PMC backend: XML parsing, esearch/efetch wiring, opt-in dispatch."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from researchclaw.literature import pubmed_client
from researchclaw.literature.models import Paper
from researchclaw.literature.pubmed_client import search_pubmed
from researchclaw.literature.search import _DEFAULT_SOURCES, search_papers

_PUBMED_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>12345</PMID>
      <Article>
        <Journal><Title>Journal of Neuroscience</Title>
          <JournalIssue><PubDate><Year>2019</Year></PubDate></JournalIssue></Journal>
        <ArticleTitle>Sleep and memory consolidation</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">Sleep matters.</AbstractText>
          <AbstractText Label="RESULTS">It consolidates memory.</AbstractText>
        </Abstract>
        <AuthorList>
          <Author><LastName>Walker</LastName><ForeName>Matthew</ForeName>
            <AffiliationInfo><Affiliation>UC Berkeley</Affiliation></AffiliationInfo></Author>
          <Author><CollectiveName>Sleep Consortium</CollectiveName></Author>
        </AuthorList>
      </Article>
      <MeshHeadingList>
        <MeshHeading><DescriptorName>Sleep</DescriptorName></MeshHeading>
        <MeshHeading><DescriptorName>Memory</DescriptorName></MeshHeading>
      </MeshHeadingList>
    </MedlineCitation>
    <PubmedData><ArticleIdList>
      <ArticleId IdType="pubmed">12345</ArticleId>
      <ArticleId IdType="doi">10.1234/sleep</ArticleId>
    </ArticleIdList></PubmedData>
  </PubmedArticle>
  <PubmedArticle><MedlineCitation><PMID>9</PMID></MedlineCitation></PubmedArticle>
</PubmedArticleSet>
"""


class TestParsePubmed:
    def test_parses_article_and_skips_malformed(self) -> None:
        with patch.object(pubmed_client, "_request_with_retry", return_value=_PUBMED_XML):
            papers = pubmed_client._efetch(["12345", "9"], db="pubmed", email="e", api_key="")
        assert len(papers) == 1
        p = papers[0]
        assert p.paper_id == "pubmed-12345"
        assert p.title == "Sleep and memory consolidation"
        assert p.year == 2019
        assert p.doi == "10.1234/sleep"
        assert p.venue == "Journal of Neuroscience"
        assert p.source == "pubmed"
        assert p.categories == ("Sleep", "Memory")
        assert p.abstract == "BACKGROUND: Sleep matters. RESULTS: It consolidates memory."
        assert [a.name for a in p.authors] == ["Matthew Walker", "Sleep Consortium"]
        assert p.authors[0].affiliation == "UC Berkeley"

    def test_unparseable_xml_returns_empty(self) -> None:
        with patch.object(pubmed_client, "_request_with_retry", return_value="<not xml"):
            assert pubmed_client._efetch(["1"], db="pubmed", email="e", api_key="") == []


class TestSearchPubmed:
    def test_esearch_params_and_chaining(self) -> None:
        calls: list[tuple[str, dict[str, str]]] = []

        def fake(url: str, params: dict[str, str]) -> str:
            calls.append((url, params))
            if "esearch" in url:
                return json.dumps({"esearchresult": {"idlist": ["12345"]}})
            return _PUBMED_XML

        with patch.object(pubmed_client, "_request_with_retry", side_effect=fake):
            papers = search_pubmed("sleep memory", limit=500, year_min=2010)

        assert [p.paper_id for p in papers] == ["pubmed-12345"]
        esearch_params = calls[0][1]
        assert esearch_params["retmax"] == "100"  # capped
        assert esearch_params["mindate"] == "2010" and esearch_params["datetype"] == "pdat"
        assert calls[1][1]["id"] == "12345"

    def test_no_hits_skips_efetch(self) -> None:
        with patch.object(
            pubmed_client, "_request_with_retry",
            return_value=json.dumps({"esearchresult": {"idlist": []}}),
        ) as req:
            assert search_pubmed("nothing") == []
        assert req.call_count == 1

    def test_unsupported_db_falls_back_to_pubmed(self) -> None:
        with patch.object(pubmed_client, "_esearch", return_value=[]) as es:
            search_pubmed("q", db="bogus")
        assert es.call_args.kwargs["db"] == "pubmed"


class TestPubmedIsOptIn:
    def test_not_a_default_source(self) -> None:
        assert "pubmed" not in _DEFAULT_SOURCES and "pmc" not in _DEFAULT_SOURCES

    def test_dispatched_when_requested(self, tmp_path: Path) -> None:
        paper = Paper(paper_id="pubmed-1", title="PM Hit", source="pubmed")
        with (
            patch("researchclaw.literature.search.search_pubmed", return_value=[paper]) as pm,
            patch("researchclaw.literature.cache._DEFAULT_CACHE_DIR", tmp_path),
            patch("time.sleep"),
        ):
            papers = search_papers("q", sources=("pubmed",))
        assert pm.call_args.kwargs["db"] == "pubmed"
        assert [p.title for p in papers] == ["PM Hit"]
