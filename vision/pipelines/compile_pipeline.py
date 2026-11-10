"""Compile three container components to a Vertex-compatible KFP v2 DAG."""
import argparse
from pathlib import Path

from kfp import compiler, dsl


def make_pipeline(image):
    if '@sha256:' not in image:
        raise ValueError('Pipeline image must use an immutable digest')

    @dsl.container_component
    def preprocess_data(bundle_uri: str, bundle_sha256: str, manifest_sha256: str,
                        output_prefix: str, prepared_receipt: dsl.OutputPath(str)):
        return dsl.ContainerSpec(
            image=image, command=['/app/.venv/bin/python', '/app/pipeline_steps.py'],
            args=['preprocess', '--bundle-uri', bundle_uri, '--bundle-sha256', bundle_sha256,
                  '--manifest-sha256', manifest_sha256, '--output-prefix', output_prefix,
                  '--receipt', prepared_receipt])

    @dsl.container_component
    def evaluate_model(prepared_receipt: str, checkpoint_uri: str, checkpoint_sha256: str,
                       reference_uri: str, reference_sha256: str, output_prefix: str,
                       evaluation_receipt: dsl.OutputPath(str)):
        return dsl.ContainerSpec(
            image=image, command=['/app/.venv/bin/python', '/app/pipeline_steps.py'],
            args=['evaluate', '--prepared-receipt', prepared_receipt,
                  '--checkpoint-uri', checkpoint_uri, '--checkpoint-sha256', checkpoint_sha256,
                  '--reference-uri', reference_uri, '--reference-sha256', reference_sha256,
                  '--output-prefix', output_prefix, '--receipt', evaluation_receipt])

    @dsl.container_component
    def publish_report(evaluation_receipt: str, output_prefix: str,
                       report_uri: dsl.OutputPath(str)):
        return dsl.ContainerSpec(
            image=image, command=['/app/.venv/bin/python', '/app/pipeline_steps.py'],
            args=['publish', '--evaluation-receipt', evaluation_receipt,
                  '--output-prefix', output_prefix, '--receipt', report_uri])

    @dsl.pipeline(name='pawguide-vision-evaluation',
                  description='Validate/preprocess frozen data, evaluate a fixed checkpoint, publish a verified report.')
    def pipeline(bundle_uri: str, bundle_sha256: str, manifest_sha256: str,
                 checkpoint_uri: str, checkpoint_sha256: str, reference_uri: str,
                 reference_sha256: str, output_prefix: str) -> str:
        prepared = preprocess_data(bundle_uri=bundle_uri, bundle_sha256=bundle_sha256,
                                   manifest_sha256=manifest_sha256, output_prefix=output_prefix)
        prepared.set_cpu_limit('4').set_memory_limit('8G').set_caching_options(False)
        evaluated = evaluate_model(prepared_receipt=prepared.outputs['prepared_receipt'],
                                   checkpoint_uri=checkpoint_uri, checkpoint_sha256=checkpoint_sha256,
                                   reference_uri=reference_uri, reference_sha256=reference_sha256,
                                   output_prefix=output_prefix)
        evaluated.set_cpu_limit('4').set_memory_limit('8G').set_caching_options(False)
        published = publish_report(evaluation_receipt=evaluated.outputs['evaluation_receipt'],
                                   output_prefix=output_prefix)
        published.set_cpu_limit('1').set_memory_limit('2G').set_caching_options(False)
        return published.outputs['report_uri']

    return pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(make_pipeline(args.image), str(args.output))
    print(args.output)


if __name__ == '__main__':
    main()
