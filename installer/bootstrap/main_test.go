package main

import (
	"archive/zip"
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

func archive(name string) []byte {
	var b bytes.Buffer
	z := zip.NewWriter(&b)
	f, _ := z.Create(name)
	f.Write([]byte("test"))
	z.Close()
	return b.Bytes()
}
func TestUnpack(t *testing.T) {
	d := t.TempDir()
	if e := unpack(archive("backend/file.txt"), d); e != nil {
		t.Fatal(e)
	}
	b, e := os.ReadFile(filepath.Join(d, "backend", "file.txt"))
	if e != nil || string(b) != "test" {
		t.Fatal(e)
	}
}
func TestTraversal(t *testing.T) {
	for _, s := range []string{"../outside.txt", "/absolute", "C:/escape", "a\\b"} {
		if e := unpack(archive(s), t.TempDir()); e == nil {
			t.Fatalf("accepted %s", s)
		}
	}
}
func TestNoOverwrite(t *testing.T) {
	d := t.TempDir()
	os.WriteFile(filepath.Join(d, "existing"), []byte("original"), 0644)
	if e := unpack(archive("existing"), d); e == nil {
		t.Fatal("overwrote existing")
	}
	b, _ := os.ReadFile(filepath.Join(d, "existing"))
	if string(b) != "original" {
		t.Fatal("changed existing")
	}
}
