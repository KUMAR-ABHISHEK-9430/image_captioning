"""SPICE deps: CoreNLP jars from Maven Central + a Java 11 JRE (SPICE needs Nashorn, removed in Java 15)."""
import os
import tarfile
import urllib.request

from pycocoevalcap.spice import spice

MAVEN = "https://repo1.maven.org/maven2/edu/stanford/nlp/stanford-corenlp/3.6.0/"
JRE_URL = "https://api.adoptium.net/v3/binary/latest/11/ga/linux/x64/jre/hotspot/normal/eclipse"
LIB = os.path.join(os.path.dirname(spice.__file__), "lib")
JRE_DIR = os.path.expanduser(os.environ.get("SPICE_JAVA_HOME", "~/.cache/spice-jre11"))


def fetch(url, dst=None):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req) as r:
        data = r.read()
    dst = dst or os.path.join("/tmp", "spice_download")
    with open(dst, "wb") as f:
        f.write(data)
    return dst


def main():
    for name in ("stanford-corenlp-3.6.0.jar", "stanford-corenlp-3.6.0-models.jar"):
        dst = os.path.join(LIB, name)
        if not os.path.exists(dst):
            print("downloading", name)
            fetch(MAVEN + name, dst)
    if not os.path.exists(os.path.join(JRE_DIR, "bin", "java")):
        print("downloading Java 11 JRE")
        tgz = fetch(JRE_URL)
        with tarfile.open(tgz) as t:
            top = t.getnames()[0].split("/")[0]
            t.extractall(os.path.dirname(JRE_DIR), filter="tar")
        os.rename(os.path.join(os.path.dirname(JRE_DIR), top), JRE_DIR)
    print("SPICE ready:", LIB, JRE_DIR)


if __name__ == "__main__":
    main()
