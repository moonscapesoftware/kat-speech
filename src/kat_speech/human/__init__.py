"""Human recordings: references, never truth.

Everything else in KAT-Speech is synthetic and its truth comes from construction. Human speech
has no construction truth; the values here are references measured by someone else (a
laryngograph pitch track, hand-checked LPC formants) and are labelled "reference" in every
record. Each source keeps its own licence, separate from the synthetic set:

  ptdb_tug     bundled subset, Open Database License 1.0 (share-alike), own folder
  hillenbrand  NOT bundled: a fetch script and checksums only. The recordings are hosted
               "with permission from Jim Hillenbrand" in Santiago Barreda's GitHub repository;
               that repository's MIT licence is Barreda's and does not license the recordings
               for redistribution by others.

No audio is stored in this package; the checksum lists are.
"""
