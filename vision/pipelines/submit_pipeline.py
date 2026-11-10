"""Prepare or submit a PipelineJob with the active gcloud user's credentials.

The saved request contains resource names/configuration, never access tokens.
Preparing the request is the default; use --submit to launch the workflow.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import urllib.parse
import urllib.request
import urllib.error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--parameters', type=Path, required=True)
    parser.add_argument('--job-id', required=True)
    parser.add_argument('--project', default='new-acp-workspace')
    parser.add_argument('--region', default='us-central1')
    parser.add_argument('--service-account', default='pawguide-vision-train@new-acp-workspace.iam.gserviceaccount.com')
    parser.add_argument('--pipeline-root', default='gs://pawguide-dvc-yvonneqiu/vision-ms3/pipelines/artifacts')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z][a-z0-9-]{0,127}', args.job_id):
        parser.error('Use a lowercase alphanumeric/hyphen job ID starting with a letter')
    request_body = {'displayName': args.job_id,
                    'pipelineSpec': json.loads(args.spec.read_text()),
                    'serviceAccount': args.service_account,
                    'runtimeConfig': {'gcsOutputDirectory': args.pipeline_root,
                                      'parameterValues': json.loads(args.parameters.read_text())},
                    'labels': {'project-component': 'pawguide-vision', 'milestone': 'ms3'}}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'request.json').write_text(json.dumps(request_body, indent=2) + '\n')
    if not args.submit:
        print('Prepared request:', args.output / 'request.json')
        return
    token = subprocess.check_output(['gcloud', 'auth', 'print-access-token'], text=True).strip()
    endpoint = (f'https://{args.region}-aiplatform.googleapis.com/v1/projects/{args.project}'
                f'/locations/{args.region}/pipelineJobs?'
                + urllib.parse.urlencode({'pipelineJobId': args.job_id}))
    request = urllib.request.Request(endpoint, data=json.dumps(request_body).encode(),
                                     headers={'Authorization': 'Bearer ' + token,
                                              'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request) as response:
            submitted = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode()
        (args.output / 'submission-error.json').write_text(detail + '\n')
        raise SystemExit(f'Pipeline submission failed ({error.code}): {detail}') from None
    (args.output / 'submitted.json').write_text(json.dumps(submitted, indent=2) + '\n')
    print(json.dumps({'name': submitted['name'], 'state': submitted.get('state')}))


if __name__ == '__main__':
    main()
