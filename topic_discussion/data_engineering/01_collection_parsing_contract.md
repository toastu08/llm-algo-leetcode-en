# 01 Collection, Parsing, and Source Contract

## Learning Questions

The first step in data processing is not to call a parser directly, but to identify the content type, choose a parsing path, and save the source and failure information. Files with the same extension may contain different content; being parseable as text does not mean that the information in structure, tables, or images has been reliably preserved.

## How Content Passes Through Detection, Routing, and Parsing

| Stage | Input | Output | What to check |
|:---|:---|:---|:---|
| Content detection | files, web pages, databases/APIs, or media objects | content type, encoding, language, size | do not rely only on the file extension |
| Routing | content type and extractability | parser / OCR / table / media handler | parser version and fallback path |
| Structured parsing | raw content | text, paragraphs, tables, metadata, and errors | whether structure and order are lost |
| Source recording | raw object and processing process | source, license, time, hash, logs | whether it is traceable and rerunnable |

![Heterogeneous sources form structured data after detection and routing](../../docs/public/topic_discussion/data_engineering/data_parsing_routing.svg)

## Which Fields Allow the Parsing Process to Be Replayed

| Field | Example meaning | Used for which later judgment |
|:---|:---|:---|
| `source_id` / `source_uri` | where the data comes from | lineage, license, and incremental updates |
| `content_type` / `language` | content and language identification result | choose parsing and quality rules |
| `parser_version` / `route` | which processing branch was used | replay or compare parsing results |
| `text` / `structure` | consumable body text and structure information | training samples, chunks, or evaluation objects |
| `parse_status` / `error` | success, fallback, or failure reason | prevent silent content loss |

## How Parsing Results Enter Different Data Paths

| Capability to supplement | Entry point | Role in this page |
|:---|:---|:---|
| Configuration, paths, and resource release | [Part 00 · 04 Configuration and I/O](../../00_Prerequisites/04_Python_Config_and_Data_Entry.ipynb) | Manage input locations, temporary files, and configuration contracts |
| Training data interface | [Part 02 · 32 SFT Data Admission and Length Audit](../../02_PyTorch_Algorithms/32_Data_Engineering_for_SFT.ipynb) | Preserve source and parsing status before converting structured content into training samples |
| Media input and deployment | [Multimodal Inference](../multimodal/intro.md), [Deployment and Heterogeneous](../deployment_heterogeneous/intro.md) | Record the processing path and device dependencies when handling inputs such as images and PDF/OCR |

## What Result Counts as Parsing Complete

A parsing result must contain both structured content and a list of failed samples. Each sample should state its source, parsing path, and structure preservation, and whether retry, fallback, or manual handling was used on failure; body text alone without these records cannot support subsequent quality judgment.
