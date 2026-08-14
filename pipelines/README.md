# Tunnel Inspection Pipelines

```text
pipelines/
├── vision/       YOLO detection, SAM segmentation, masks, and detection JSON
├── report/       detection JSON formatting and LLM Markdown reports
└── inspection/   end-to-end vision and report orchestration
```

Vision inference:

```bash
python pipelines/vision/scripts/run_single.py --input path/to/image.jpg
```

Generate a report from existing detection JSON:

```bash
python pipelines/report/scripts/generate_report.py --input path/to/result.json
```

Run the complete pipeline:

```bash
python pipelines/inspection/scripts/run_single.py --input path/to/image.jpg
```
