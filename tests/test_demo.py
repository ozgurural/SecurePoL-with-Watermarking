from securepol.cli import main


def test_the_demo_ends_as_it_should(capsys):
    assert main(["demo"]) == 0
    told = capsys.readouterr().out
    assert told.count("ACCEPTED") == 1 and told.count("REJECTED") == 2
    assert told.count("MARK FOUND") == 1 and told.count("NO MARK") == 1
