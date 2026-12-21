use Unicode::Normalize qw(NFD);

# Keep book.pdf at the root and direct XeLaTeX and Biber scratch files to build/.
$aux_dir = 'build';
$emulate_aux = 1;
# Resolve the index style from the project root even with a separate aux directory.
$makeindex_fudge = 0;

# Add sort keys only on the way into MakeIndex. The reader still gets
# the original spellings and page numbers from the .idx file.
$makeindex = 'internal book_index %S %D %O';
sub index_sort_key {
    my ($label) = @_;
    my $key = NFD($label);
    # Sort a model like Qwen3-Omni as version 3.0, before Qwen3.5-Omni.
    $key =~ s/^([A-Za-z]+\d+)(?=-)/$1.0/;
    $key =~ s/[\p{M}\p{Pd}]//g;  # Ignore accents and dashes.
    return $key eq $label ? $label : "$key\@$label";
}

sub book_index {
    my ($source, $dest, @options) = @_;
    (my $log = $source) =~ s/\.idx$/.ilg/;
    open my $entries, '<:encoding(UTF-8)', $source or die "$source: $!";
    open my $index, '|-', 'makeindex', '-l', '-r', '-s', 'manuscript/style/subject-index.ist',
        @options, '-i', '-t', $log, '-o', $dest or die "makeindex: $!";
    binmode $index, ':encoding(UTF-8)';
    while (<$entries>) {
        # Apply the key separately to the heading and any subentry.
        s/^\\indexentry\{\K([^{}|]+)/join('!', map { index_sort_key($_) } split '!', $1, -1)/e;
        print $index $_;
    }
    close $index or return 1;

    # MakeIndex can silently return success after dropping entries.
    open my $report, '<', $log or die "$log: $!";
    my $summary = join '', <$report>;
    die "Check $log for index errors\n"
        unless $summary =~ /, 0 rejected\)/ && $summary =~ /, 0 warnings\)/;
    return 0;
}
