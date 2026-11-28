.PHONY: all render clean preview

all: render
	git add docs/ _freeze/
	git status

render:
	quarto render

preview:
	quarto preview

clean:
	rm -rf docs/*
